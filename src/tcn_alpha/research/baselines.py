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


# ---- placebo generators --------------------------------------------------------------------------
@dataclass(frozen=True)
class _Arr:
    """One tf's bars as numpy arrays (times are UTC epoch microseconds)."""

    open_us: np.ndarray
    close_us: np.ndarray
    mid_c: np.ndarray
    ask_l: np.ndarray
    bid_h: np.ndarray
    kz: np.ndarray  # killzone name at each bar's ts_close
    ym: np.ndarray  # UTC year*12 + month-1 at ts_close


def _arrays(b: pl.DataFrame) -> _Arr:
    tc = b["ts_close"]
    return _Arr(b["ts_open"].dt.epoch("us").to_numpy(), tc.dt.epoch("us").to_numpy(),
                ((b["bid_c"] + b["ask_c"]) / 2).to_numpy(), b["ask_l"].to_numpy(), b["bid_h"].to_numpy(),
                killzone_labels(tc).to_numpy(), (tc.dt.year().cast(pl.Int64) * 12 + tc.dt.month() - 1).to_numpy())


def _dt(us: int) -> dt.datetime:
    return EPOCH + dt.timedelta(microseconds=int(us))


def _placebo_frame(rows: list[dict]) -> pl.DataFrame:
    schema = {"candidate_id": pl.String, "known_at": UTC_US, "tf": pl.String, "direction": pl.Int64,
              "entry_ref": pl.Float64, "sl": pl.Float64, "tp": pl.Float64, "real_id": pl.String,
              "draw": pl.Int64, "killzone": pl.String, "s3_at": UTC_US, "zone_top": pl.Float64,
              "zone_bottom": pl.Float64}
    return pl.DataFrame(rows, schema=schema)


def _placebo_row(r: dict, tag: str, k: int, j: int, A: _Arr) -> dict:
    """Placebo candidate decided on bar j: same direction and SL/TP pip distances from its own entry_ref."""
    d, ref = int(r["direction"]), float(A.mid_c[j])
    return {"candidate_id": f"{r['candidate_id']}#{tag}{k}", "known_at": _dt(A.close_us[j]), "tf": r["tf"],
            "direction": d, "entry_ref": ref, "sl": ref - d * abs(r["entry_ref"] - r["sl"]),
            "tp": ref + d * abs(r["tp"] - r["entry_ref"]), "real_id": r["candidate_id"], "draw": k,
            "killzone": str(A.kz[j]), "s3_at": None, "zone_top": None, "zone_bottom": None}


def _decision_idx(A: _Arr, known_at: pl.Series) -> np.ndarray:
    """Index of the bar before the first bar opening at/after known_at (the label's entry bar minus one)."""
    return np.searchsorted(A.open_us, known_at.dt.epoch("us").to_numpy(), side="left") - 1


def matched_random_entries(real: pl.DataFrame, bars, cfg: BaselineConfig,
                           exclude_from: pl.DataFrame | None = None) -> pl.DataFrame:
    """`cfg.k_draws` placebo entries per real candidate, seeded by `cfg.seed` (deterministic).

    Matched: direction, SL and TP distance in price from the entry reference, tf, horizon (via the common
    labeller), killzone label and UTC calendar month of the decision bar. The decision bar is a random bar
    of the same tf with that killzone and month whose entry bar and full horizon are visible, and which is
    farther than `cfg.exclude_bars` from the decision bar of ANY candidate in `exclude_from` (default
    `real`; pass the full unfiltered set so warmup/censored candidates also protect their neighbourhood).
    A candidate whose killzone/month has no eligible bar gets no placebo (visible as missing real_id)."""
    check_candidates(real)
    rng = np.random.default_rng(cfg.seed)
    real = real.sort("known_at", "candidate_id")
    ex_all = real if exclude_from is None else exclude_from
    rows: list[dict] = []
    for tf in real["tf"].unique(maintain_order=True):
        A = _arrays(_bars_for(bars, tf))
        n = len(A.close_us)
        excl = np.zeros(n, dtype=bool)
        for i in _decision_idx(A, ex_all.filter(pl.col("tf") == tf)["known_at"]):
            excl[max(0, i - cfg.exclude_bars) : max(0, i + cfg.exclude_bars + 1)] = True
        ok = ~excl & (np.arange(n) + cfg.horizon <= n - 1)
        sub = real.filter(pl.col("tf") == tf)
        kz = killzone_labels(sub["known_at"]).to_list()
        ym = (sub["known_at"].dt.year().cast(pl.Int64) * 12 + sub["known_at"].dt.month() - 1).to_list()
        pools: dict[tuple, np.ndarray] = {}
        for r, z, m in zip(sub.iter_rows(named=True), kz, ym):
            pool = pools.setdefault((z, m), np.flatnonzero(ok & (A.kz == z) & (A.ym == m)))
            if pool.size == 0:
                continue
            for k, j in enumerate(rng.choice(pool, size=cfg.k_draws, replace=pool.size < cfg.k_draws)):
                rows.append(_placebo_row(r, "r", k, int(j), A))
    return _placebo_frame(rows)


def _first_tap(A: _Arr, s3: int, d: int, top: float, bot: float, allowed: np.ndarray, w2: int, jmax: int):
    """First bar after `s3` (within w2 bars, <= jmax) that satisfies the S4 rule of labels/setups.py for a
    zone [bot, top]: executable-side wick enters it, mid close has not gone through the far edge (a close
    through it ends the setup, also on that bar), and the bar's killzone is allowed."""
    a, b = s3 + 1, min(s3 + w2, jmax) + 1
    if b <= a:
        return None
    mid = A.mid_c[a:b]
    through = mid < bot if d > 0 else mid > top
    stop = int(np.argmax(through)) if through.any() else len(mid)
    touch = (A.ask_l[a:b] <= top) if d > 0 else (A.bid_h[a:b] >= bot)
    hit = np.flatnonzero((touch & allowed[a:b])[:stop])
    return a + int(hit[0]) if hit.size else None


def placebo_zone_entries(real: pl.DataFrame, bars, cfg: BaselineConfig) -> pl.DataFrame:
    """`cfg.k_draws` placebo-zone entries per real candidate (needs s3_at, zone_top, zone_bottom).

    Anchor and timing: the real candidate's own S3 bar, so the sweep / structure-shift context is shared.
    Height: the real zone height. Distance from price: delta = direction * (mid close at S3 - near edge)
    is measured for every real candidate; each draw takes a delta at random from the real deltas of the
    same tf and direction, so the distance distribution is matched while the location is random. The
    placebo zone is [near - h, near] below price (long) or [near, near + h] above (short). The entry is the
    first S4-rule tap within `cfg.w2_bars` bars (see `_first_tap`) in an allowed killzone. Draws without a
    tap yield no placebo (the real candidate always had one, so placebo n is smaller; report it).
    SL/TP keep the real pip distances from the placebo entry reference."""
    check_candidates(real)
    missing = [c for c in ("s3_at", "zone_top", "zone_bottom") if c not in real.columns]
    if missing:
        raise ValueError(f"placebo_zone_entries needs columns {missing}")
    rng = np.random.default_rng(cfg.seed)
    real = real.sort("known_at", "candidate_id")
    allowed_names = (set(cfg.allowed_killzones) if cfg.allowed_killzones is not None
                     else set(killzone_labels(real["known_at"]).to_list()))
    rows: list[dict] = []
    for tf in real["tf"].unique(maintain_order=True):
        A = _arrays(_bars_for(bars, tf))
        n, allowed = len(A.close_us), np.isin(A.kz, list(allowed_names))
        sub = real.filter(pl.col("tf") == tf)
        s3 = np.searchsorted(A.close_us, sub["s3_at"].dt.epoch("us").to_numpy(), side="left")
        found = s3 < n
        found[found] = A.close_us[s3[found]] == sub["s3_at"].dt.epoch("us").to_numpy()[found]
        recs = [r for r, f in zip(sub.iter_rows(named=True), found) if f]
        s3 = s3[found]
        deltas: dict[int, list[float]] = {}
        meta = []
        for r, i in zip(recs, s3):
            d, p3 = int(r["direction"]), float(A.mid_c[i])
            near = r["zone_top"] if d > 0 else r["zone_bottom"]
            meta.append((p3, r["zone_top"] - r["zone_bottom"]))
            deltas.setdefault(d, []).append(max(d * (p3 - near), 0.0))
        for r, i, (p3, h) in zip(recs, s3, meta):
            d = int(r["direction"])
            for k, dl in enumerate(rng.choice(np.asarray(deltas[d]), size=cfg.k_draws)):
                top, bot = (p3 - dl, p3 - dl - h) if d > 0 else (p3 + dl + h, p3 + dl)
                j = _first_tap(A, int(i), d, top, bot, allowed, cfg.w2_bars, n - 1 - cfg.horizon)
                if j is not None:
                    rows.append({**_placebo_row(r, "z", k, j, A), "s3_at": r["s3_at"], "zone_top": top,
                                 "zone_bottom": bot})
    return _placebo_frame(rows)
