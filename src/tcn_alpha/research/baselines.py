"""Rule-only SMC backtest and matched baselines, net of costs (roadmap P2.5; PLAN §5, smc-spec §5, §7).

SYNTHETIC-FIRST HARNESS: every function takes its data as arguments (candidates, bars, optional S5,
cost model). Nothing here reads `data/`; only `main()` (the CLI for the post-G1 real run) loads files.

Arms, all evaluated through the same P2.4 labeller (`labels.barrier.label_candidates`), so costs,
entry timing (t+1 executable open), tie rules and R definition are identical across arms:
  real          every candidate is a trade at its own SL/TP (rule-only SMC)
  random_entry  K placebo entries per real candidate: same direction, same SL/TP distances (pips from
                the entry reference), same tf and horizon, at a random bar of the same killzone label
                and the same UTC calendar month, outside +-`exclude_bars` of every real decision bar
  placebo_zone  the same setup context (anchored at the real S3 bar) but the zone is random: same
                height, distance from price drawn from the real candidates' distance distribution
                (same tf and direction); entry mirrors the S4 rule of labels/setups.py (executable-side
                touch, close not through the far edge, allowed killzone, within W2 bars). SL/TP keep the
                real pip distances from the entry reference. News/rollover gates are NOT mirrored.

Exclusions before any metric (counted, in this order): `warmup`, null t0/t1, `censored`,
`entry_beyond_barrier`. Metrics are per trade in R net of spread, slippage and commission.
Consistency: the engine (`backtest.engine.run_backtest`) replays the same candidates; its time exits
fill at the NEXT bar open (an order submitted on bar iv fills on iv+1), the label exits at bar iv's
close, so they agree exactly only without an open/close gap (see `check_label_engine`).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl

from tcn_alpha.backtest.broker import Order
from tcn_alpha.backtest.engine import run_backtest
from tcn_alpha.labels.barrier import label_candidates
from tcn_alpha.smc.sessions import KILLZONES

EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
NY_TZ = "America/New_York"
UTC_US = pl.Datetime("us", "UTC")
CAND_REQUIRED = ("candidate_id", "known_at", "tf", "direction", "entry_ref", "sl", "tp")


@dataclass(frozen=True)
class BaselineConfig:
    """Every field is a trial parameter (logged via `as_dict`)."""

    horizon: int  # vertical barrier in entry-TF bars (same for real and placebos)
    k_draws: int = 200  # placebo draws per real candidate
    seed: int = 0
    exclude_bars: int = 12  # random entries avoid +-this many bars around any real decision bar
    w2_bars: int = 24  # placebo-zone S4 window; set to SetupParams.W2 of the candidates
    allowed_killzones: tuple[str, ...] | None = None  # None: the killzones present on the real candidates
    units: float = 100_000.0
    pip: float = 1e-4
    test_span: dt.timedelta = dt.timedelta(days=90)  # per-fold window (walk_forward_folds)
    n_boot: int = 1000  # SPA bootstrap draws

    def __post_init__(self) -> None:
        if self.horizon < 1 or self.k_draws < 1 or self.exclude_bars < 0 or self.w2_bars < 1:
            raise ValueError("horizon, k_draws, w2_bars >= 1 and exclude_bars >= 0 are required")
        if self.units <= 0 or self.pip <= 0 or self.test_span <= dt.timedelta(0) or self.n_boot < 2:
            raise ValueError("units, pip, test_span > 0 and n_boot >= 2 are required")

    def as_dict(self) -> dict:
        kz = None if self.allowed_killzones is None else list(self.allowed_killzones)
        return {**self.__dict__, "allowed_killzones": kz, "test_span": self.test_span.total_seconds() / 86400.0}


def killzone_labels(ts: pl.Series) -> pl.Series:
    """Killzone name (smc.sessions.KILLZONES, NY wall-clock minute, half-open) at each instant, else "none".

    Same convention as the sessions detector evaluated at a bar's ts_close, so a bar's label equals the
    `killzone` a candidate generated on that bar carries."""
    local = ts.dt.convert_time_zone(NY_TZ)
    minute = local.dt.hour().cast(pl.Int32) * 60 + local.dt.minute().cast(pl.Int32)
    expr = pl.lit("none")
    for name, (a, b) in KILLZONES.items():
        expr = pl.when((pl.col("m") >= a) & (pl.col("m") < b)).then(pl.lit(name)).otherwise(expr)
    return pl.DataFrame({"m": minute}).select(expr.alias("kz"))["kz"]


def _bars_for(bars: pl.DataFrame | Mapping[str, pl.DataFrame], tf: str) -> pl.DataFrame:
    return (bars if isinstance(bars, pl.DataFrame) else bars[tf]).sort("ts_close")


def check_candidates(cands: pl.DataFrame) -> None:
    missing = [c for c in CAND_REQUIRED if c not in cands.columns]
    if missing:
        raise ValueError(f"candidates missing {missing}")
    if cands["candidate_id"].n_unique() != cands.height:
        raise ValueError("candidate_id must be unique")


def label_set(cands: pl.DataFrame, bars, s5: pl.DataFrame | None, cfg: BaselineConfig, costs=None) -> pl.DataFrame:
    """The one labelling call used for every arm (identical horizon, costs, units, pip)."""
    return label_candidates(cands, bars, s5, horizon=cfg.horizon, costs=costs, units=cfg.units, pip=cfg.pip)


def split_usable(labelled: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
    """Rows eligible for metrics/CV and the exclusion counts. Reasons are exclusive, applied in order:
    warmup, null_t0_t1, censored, entry_beyond_barrier."""
    cols = set(labelled.columns)
    steps = [
        ("warmup", pl.col("warmup").fill_null(False) if "warmup" in cols else pl.lit(False)),
        ("null_t0_t1", pl.col("t0").is_null() | pl.col("t1").is_null()),
        ("censored", pl.col("censored")),
        ("entry_beyond_barrier", pl.col("exit_reason") == "entry_beyond_barrier"),
    ]
    counts: dict[str, int] = {}
    rest = labelled
    for name, bad in steps:
        counts[name] = rest.filter(bad).height
        rest = rest.filter(~bad)
    if rest["ret_R"].null_count():
        raise AssertionError("usable rows must have ret_R")
    return rest, counts


# ---- engine replay and label-vs-engine consistency ----------------------------------------------
class CandidateStrategy:
    """Takes every candidate as a market trade at its absolute SL/TP; closes it after `horizon` bars.

    The decision bar of a candidate is the bar BEFORE the first bar opening at/after `known_at` (the same
    entry bar the labeller picks), so the order fills at that bar's open. Candidates whose entry bar is
    the first bar of the data have no decision bar and are not traded."""

    def __init__(self, cands: pl.DataFrame, open_us: np.ndarray, horizon: int, units: float) -> None:
        self.horizon, self.units = horizon, units
        dec = np.searchsorted(open_us, cands["known_at"].dt.epoch("us").to_numpy(), side="left") - 1
        self.by_bar: dict[int, list[tuple]] = {}
        rows = zip(cands["candidate_id"], cands["direction"], cands["sl"], cands["tp"])
        for i, (cid, d, sl, tp) in zip(dec, rows):
            if i >= 0:
                self.by_bar.setdefault(int(i), []).append((cid, int(d), float(sl), float(tp)))
        self.n = -1
        self.first_seen: dict[str, int] = {}
        self.closing: set[str] = set()

    def on_bar(self, bar, broker) -> None:
        self.n += 1
        for p in broker.positions():
            held_from = self.first_seen.setdefault(p.id, self.n)  # first bar after the entry fill
            if self.n - held_from + 1 >= self.horizon and p.id not in self.closing:
                self.closing.add(p.id)
                broker.close_position(p.id)  # fills at the next bar's open
        for cid, d, sl, tp in self.by_bar.get(self.n, ()):
            broker.submit(Order(side=d, units=self.units, type="market", sl=sl, tp=tp, tag=cid))


def engine_ledger(cands: pl.DataFrame, bars, s5: pl.DataFrame | None, cfg: BaselineConfig, costs=None):
    """Replay `cands` through run_backtest (one run per tf). Returns (ledger with r_multiple, rejected tags)."""
    check_candidates(cands)
    parts, rejected = [], []
    for tf in cands["tf"].unique(maintain_order=True):
        b = _bars_for(bars, tf)
        sub = cands.filter(pl.col("tf") == tf)
        strat = CandidateStrategy(sub, b["ts_open"].dt.epoch("us").to_numpy(), cfg.horizon, cfg.units)
        res = run_backtest(b, strat, s5=s5, cost_model=costs, close_at_end=True)
        parts.append(res.trades)
        rejected += [o.tag for o, _ in res.rejected]
    return pl.concat(parts), rejected


_ENGINE_CLASS = {"stop_loss": "sl", "take_profit": "tp", "close": "time", "end_of_data": "censored"}


@dataclass(frozen=True)
class ConsistencyReport:
    n_compared: int
    n_barrier: int  # tp/sl exits compared
    n_time: int  # time exits compared
    n_rejected: int  # entry_beyond_barrier rows the engine also refused
    max_abs_dR_barrier: float
    max_abs_dR_time: float
    mismatches: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.mismatches


def check_label_engine(labelled: pl.DataFrame, bars, s5: pl.DataFrame | None, cfg: BaselineConfig, costs=None,
                       *, tol_R: float = 1e-6, time_tol_R: float = 1e-6, raise_on_mismatch: bool = True,
                       ) -> ConsistencyReport:
    """Assert label_candidates and run_backtest agree on the same candidates.

    Compared per candidate: entry price, outcome class (tp/sl/time) and net R. Barrier exits must match to
    `tol_R`. Time exits fill at the next bar's open in the engine and at the bar's close in the label, so
    they match to `time_tol_R` only where bars are contiguous; loosen it for real data (weekend gaps).
    `entry_beyond_barrier` labels must be exactly the orders the engine rejects. Censored rows and
    candidates entering on the first bar of the data are not comparable and are skipped."""
    ledger, rejected = engine_ledger(labelled.select(*CAND_REQUIRED), bars, s5, cfg, costs)
    first_open = {tf: _bars_for(bars, tf)["ts_open"].min() for tf in labelled["tf"].unique()}
    eng = {r["tag"]: r for r in ledger.iter_rows(named=True)}
    rej = set(rejected)
    bad: list[str] = []
    nb = nt = nr = 0
    dr_b = dr_t = 0.0
    for r in labelled.iter_rows(named=True):
        cid, why = r["candidate_id"], r["exit_reason"]
        if r["censored"] or r["t0"] is None or r["entry_ts"] == first_open[r["tf"]]:
            continue
        if why == "entry_beyond_barrier":
            nr += 1
            if cid not in rej or cid in eng:
                bad.append(f"{cid}: label says entry_beyond_barrier, engine did not reject")
            continue
        e = eng.get(cid)
        if e is None:
            bad.append(f"{cid}: label {why} but no engine trade (rejected={cid in rej})")
            continue
        cls = _ENGINE_CLASS[e["exit_reason"]]
        dr = abs(e["r_multiple"] - r["ret_R"])
        if cls != why:
            bad.append(f"{cid}: outcome label={why} engine={cls}")
        if abs(e["entry_price"] - r["entry_price"]) > 1e-9:
            bad.append(f"{cid}: entry price label={r['entry_price']} engine={e['entry_price']}")
        if why == "time":
            nt, dr_t = nt + 1, max(dr_t, dr)
            if dr > time_tol_R:
                bad.append(f"{cid}: time-exit R differs by {dr:.3g}")
        else:
            nb, dr_b = nb + 1, max(dr_b, dr)
            if dr > tol_R:
                bad.append(f"{cid}: barrier R differs by {dr:.3g}")
    rep = ConsistencyReport(nb + nt, nb, nt, nr, dr_b, dr_t, tuple(bad))
    if bad and raise_on_mismatch:
        raise AssertionError(f"label/engine drift on {len(bad)} candidate(s): {bad[:5]}")
    return rep
