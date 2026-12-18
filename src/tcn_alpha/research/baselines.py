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
                real pip distances from the entry reference. Touches in a news blackout or rollover wait, as in the
                real S4 (session features are an argument).

Exclusions before any metric (counted, in this order): `warmup`, null t0/t1, `entry_beyond_barrier`,
`censored` (entry_beyond_barrier is checked first so it stays visible if the labeller also flags it censored).
`weekend` exits (force-closed before the Friday 17:00 NY close, realized P&L) are usable.
Metrics are per trade in R net of spread, slippage and commission.
Consistency: the engine (`backtest.engine.run_backtest`) replays the same candidates; time exits fill at
the NEXT bar open in both. The engine has no weekend exit, so `weekend` label rows are skipped and counted
(see `check_label_engine`).
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from tcn_alpha.backtest.broker import Order
from tcn_alpha.backtest.engine import run_backtest
from tcn_alpha.labels.barrier import label_candidates
from tcn_alpha.smc.core import run_detector
from tcn_alpha.smc.sessions import KILLZONES, SessionFeatures
from tcn_alpha.validation import cv, stats, trials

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
    block_news: bool = True  # placebo S4 gates, as SetupParams.block_news / block_rollover
    block_rollover: bool = True
    weekend_exit: bool = True  # labeller force-closes trades held into the Friday 17:00 NY close (d-0c31c)

    def __post_init__(self) -> None:
        if self.horizon < 1 or self.k_draws < 1 or self.exclude_bars < 0 or self.w2_bars < 1:
            raise ValueError("horizon, k_draws, w2_bars >= 1 and exclude_bars >= 0 are required")
        if self.units <= 0 or self.pip <= 0 or self.test_span <= dt.timedelta(0) or self.n_boot < 2:
            raise ValueError("units, pip, test_span > 0 and n_boot >= 2 are required")

    def as_dict(self) -> dict:
        kz = None if self.allowed_killzones is None else list(self.allowed_killzones)
        return {**self.__dict__, "allowed_killzones": kz, "test_span": self.test_span.total_seconds() / 86400.0}

    @classmethod
    def from_setup(cls, setup: Mapping, horizon: int, **kw) -> "BaselineConfig":
        """Config whose placebo gates mirror the generator's `SetupParams.as_dict()` (W2, killzones, news and
        rollover gates, pip); `kw` overrides the remaining fields (k_draws, seed, ...) but not these."""
        clash = {"w2_bars", "allowed_killzones", "block_news", "block_rollover", "pip"} & set(kw)
        if clash:
            raise ValueError(f"{sorted(clash)} are taken from the setup params")
        return cls(horizon=horizon, w2_bars=int(setup["W2"]), allowed_killzones=tuple(setup["killzones"]),
                   block_news=bool(setup["block_news"]), block_rollover=bool(setup["block_rollover"]),
                   pip=float(setup["pip"]), **kw)


def check_setup_agreement(cfg: BaselineConfig, setup: Mapping, candidates: pl.DataFrame | None = None) -> None:
    """Raise ValueError unless the placebo config agrees with the generator that produced the candidates:
    W2, news/rollover gates, pip, the killzone set (when cfg pins one), and the candidates' own killzones."""
    bad = []
    if cfg.w2_bars != int(setup["W2"]):
        bad.append(f"w2_bars {cfg.w2_bars} != setup W2 {setup['W2']}")
    for f in ("block_news", "block_rollover"):
        if getattr(cfg, f) != bool(setup[f]):
            bad.append(f"{f} {getattr(cfg, f)} != setup {setup[f]}")
    if cfg.pip != float(setup["pip"]):
        bad.append(f"pip {cfg.pip} != setup {setup['pip']}")
    kz = set(setup["killzones"])
    if cfg.allowed_killzones is not None and set(cfg.allowed_killzones) != kz:
        bad.append(f"allowed_killzones {sorted(cfg.allowed_killzones)} != setup {sorted(kz)}")
    if candidates is not None and "killzone" in candidates.columns:
        extra = set(candidates["killzone"].drop_nulls().unique().to_list()) - kz
        if extra:
            bad.append(f"candidates carry killzones {sorted(extra)} outside the setup's {sorted(kz)}")
    if bad:
        raise ValueError("baseline config disagrees with the candidates' generator: " + "; ".join(bad))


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
    return label_candidates(cands, bars, s5, horizon=cfg.horizon, costs=costs, units=cfg.units, pip=cfg.pip,
                            weekend_exit=cfg.weekend_exit)


def split_usable(labelled: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
    """Rows eligible for metrics/CV and the exclusion counts. Reasons are exclusive, applied in order:
    warmup, null_t0_t1, entry_beyond_barrier, censored (entry_beyond_barrier first: it counts there whether or
    not the labeller also marks it censored)."""
    cols = set(labelled.columns)
    steps = [
        ("warmup", pl.col("warmup").fill_null(False) if "warmup" in cols else pl.lit(False)),
        ("null_t0_t1", pl.col("t0").is_null() | pl.col("t1").is_null()),
        ("entry_beyond_barrier", (pl.col("exit_reason") == "entry_beyond_barrier").fill_null(False)),
        ("censored", pl.col("censored").fill_null(False)),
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
    n_weekend_skipped: int = 0  # exit_reason "weekend" rows: the engine has no weekend exit, not comparable

    @property
    def ok(self) -> bool:
        return not self.mismatches


def check_label_engine(labelled: pl.DataFrame, bars, s5: pl.DataFrame | None, cfg: BaselineConfig, costs=None,
                       *, tol_R: float = 1e-6, time_tol_R: float = 1e-6, raise_on_mismatch: bool = True,
                       ) -> ConsistencyReport:
    """Assert label_candidates and run_backtest agree on the same candidates.

    Compared per candidate: entry price, outcome class (tp/sl/time) and net R. Barrier exits must match to
    `tol_R`. Time exits fill at the NEXT bar's open in both the engine and the labeller (a close is never
    used as a fill), so they agree to `time_tol_R` including across open/close gaps.
    `entry_beyond_barrier` labels must be exactly the orders the engine rejects (checked before the censored
    filter, so they are cross-checked whether or not the labeller also marks them censored). `weekend` rows
    (force-closed before the Friday close; the engine has no such exit) are skipped and counted in
    `n_weekend_skipped`. Censored rows and candidates entering on the first bar of the data are skipped.
    (With `cfg.weekend_exit=False` no weekend rows exist and every time exit is compared.)"""
    ledger, rejected = engine_ledger(labelled.select(*CAND_REQUIRED), bars, s5, cfg, costs)
    first_open = {tf: _bars_for(bars, tf)["ts_open"].min() for tf in labelled["tf"].unique()}
    eng = {r["tag"]: r for r in ledger.iter_rows(named=True)}
    rej = set(rejected)
    bad: list[str] = []
    nb = nt = nr = nw = 0
    dr_b = dr_t = 0.0
    for r in labelled.iter_rows(named=True):
        cid, why = r["candidate_id"], r["exit_reason"]
        if r["t0"] is None or r["entry_ts"] == first_open[r["tf"]]:
            continue
        if why == "entry_beyond_barrier":
            nr += 1
            if cid not in rej or cid in eng:
                bad.append(f"{cid}: label says entry_beyond_barrier, engine did not reject")
            continue
        if why == "weekend":
            nw += 1
            continue
        if r["censored"]:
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
    rep = ConsistencyReport(nb + nt, nb, nt, nr, dr_b, dr_t, tuple(bad), n_weekend_skipped=nw)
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


def _tf_feats(session_features, tf: str) -> pl.DataFrame | None:
    return session_features if session_features is None or isinstance(session_features, pl.DataFrame) \
        else session_features[tf]


def matched_random_entries(real: pl.DataFrame, bars, cfg: BaselineConfig,
                           exclude_from: pl.DataFrame | None = None, *,
                           session_features: pl.DataFrame | Mapping[str, pl.DataFrame] | None,
                           draws: range | None = None) -> pl.DataFrame:
    """`cfg.k_draws` placebo entries per real candidate, seeded by `cfg.seed` (deterministic).

    Matched: direction, SL and TP distance in price from the entry reference, tf, horizon (via the common
    labeller), killzone label and UTC calendar month of the decision bar. The decision bar is a random bar
    of the same tf with that killzone and month whose entry bar and full horizon are visible, and which is
    farther than `cfg.exclude_bars` from the decision bar of ANY candidate in `exclude_from` (default
    `real`; pass the full unfiltered set so warmup/censored candidates also protect their neighbourhood).
    Decision bars in a news blackout / rollover are never drawn (`cfg.block_news` / `cfg.block_rollover`,
    features as in `placebo_zone_entries`): the real S4 refuses those bars, so the real arm never sits there.
    Pass `session_features=None` explicitly to disable the gates.
    A candidate whose killzone/month has no eligible bar gets no placebo (visible as missing real_id).
    `draws` (a sub-range of range(cfg.k_draws)) emits only those draw indices; the random stream is still
    consumed in full, so the union of chunks equals the unchunked result row for row."""
    check_candidates(real)
    draws = range(cfg.k_draws) if draws is None else draws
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
        ok = ~excl & (np.arange(n) + cfg.horizon <= n - 1) & ~_blocked(A, _tf_feats(session_features, tf), cfg)
        sub = real.filter(pl.col("tf") == tf)
        kz = killzone_labels(sub["known_at"]).to_list()
        ym = (sub["known_at"].dt.year().cast(pl.Int64) * 12 + sub["known_at"].dt.month() - 1).to_list()
        pools: dict[tuple, np.ndarray] = {}
        for r, z, m in zip(sub.iter_rows(named=True), kz, ym):
            pool = pools.setdefault((z, m), np.flatnonzero(ok & (A.kz == z) & (A.ym == m)))
            if pool.size == 0:
                continue
            picks = rng.choice(pool, size=cfg.k_draws, replace=pool.size < cfg.k_draws)
            for k in draws:
                rows.append(_placebo_row(r, "r", k, int(picks[k]), A))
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


def session_gate_features(bars: pl.DataFrame, tf: str, news_events: pl.DataFrame | None = None) -> pl.DataFrame:
    """Session features (ts_close, sess_in_rollover, sess_news_in_blackout) from the same detector the setup
    generator uses (`run_inputs`). Pure function of the bars and the optional news calendar."""
    return run_detector(SessionFeatures(tf, news_events), bars).features


def _blocked(A: _Arr, feats: pl.DataFrame | None, cfg: BaselineConfig) -> np.ndarray:
    """Bars where the real S4 refuses a touch: news blackout / rollover (setups.py `gate`)."""
    out = np.zeros(len(A.close_us), dtype=bool)
    if feats is None:
        return out
    f = feats.sort("ts_close")
    fu = f["ts_close"].dt.epoch("us").to_numpy()
    pos = np.minimum(np.searchsorted(fu, A.close_us), len(fu) - 1)
    if len(fu) == 0 or (fu[pos] != A.close_us).any():
        raise ValueError("session features must cover every bar's ts_close")
    if cfg.block_news and "sess_news_in_blackout" in f.columns:  # absent -> no blackout (as the generator)
        out |= f["sess_news_in_blackout"].to_numpy()[pos] == 1
    if cfg.block_rollover:
        out |= f["sess_in_rollover"].to_numpy()[pos] == 1
    return out


def placebo_zone_entries(real: pl.DataFrame, bars, cfg: BaselineConfig, *,
                         session_features: pl.DataFrame | Mapping[str, pl.DataFrame] | None,
                         draws: range | None = None) -> pl.DataFrame:
    """`cfg.k_draws` placebo-zone entries per real candidate (needs s3_at, zone_top, zone_bottom).

    Anchor and timing: the real candidate's own S3 bar, so the sweep / structure-shift context is shared.
    Height: the real zone height. Distance from price: delta = direction * (mid close at S3 - near edge)
    is measured for every real candidate; each draw takes a delta at random from the real deltas of the
    same tf and direction, so the distance distribution is matched while the location is random. The
    placebo zone is [near - h, near] below price (long) or [near, near + h] above (short). The entry is the
    first S4-rule tap within `cfg.w2_bars` bars (see `_first_tap`) in an allowed killzone. Draws without a
    tap yield no placebo (the real candidate always had one, so placebo n is smaller; report it).
    SL/TP keep the real pip distances from the placebo entry reference.

    `session_features` (one frame or {tf: frame}; see `session_gate_features`) gates touches in a news
    blackout (`cfg.block_news`) or rollover (`cfg.block_rollover`): such a touch waits, as in the real S4.
    Pass None explicitly to disable both gates (then the placebo arm gets entries the real arm is denied).
    `draws`: as in `matched_random_entries` (chunking never changes the rows)."""
    check_candidates(real)
    draws = range(cfg.k_draws) if draws is None else draws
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
        n = len(A.close_us)
        feats = _tf_feats(session_features, tf)
        allowed = np.isin(A.kz, list(allowed_names)) & ~_blocked(A, feats, cfg)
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
            dls = rng.choice(np.asarray(deltas[d]), size=cfg.k_draws)
            for k in draws:
                dl = float(dls[k])
                top, bot = (p3 - dl, p3 - dl - h) if d > 0 else (p3 + dl + h, p3 + dl)
                j = _first_tap(A, int(i), d, top, bot, allowed, cfg.w2_bars, n - 1 - cfg.horizon)
                if j is not None:
                    rows.append({**_placebo_row(r, "z", k, j, A), "s3_at": r["s3_at"], "zone_top": top,
                                 "zone_bottom": bot})
    return _placebo_frame(rows)


# ---- comparison ----------------------------------------------------------------------------------
METRICS = ("hit_rate", "mean_R", "sharpe")
ARMS = ("random_entry", "placebo_zone")


def trade_metrics(r) -> dict:
    """Per-trade metrics of net R: n, hit_rate (net R > 0), mean_R, sharpe (per trade, not annualized), total_R."""
    x = np.asarray(r, dtype=float)
    if x.size == 0:
        return {"n": 0, "hit_rate": math.nan, "mean_R": math.nan, "sharpe": math.nan, "total_R": 0.0}
    return {"n": int(x.size), "hit_rate": float((x > 0).mean()), "mean_R": float(x.mean()),
            "sharpe": stats.sharpe(x), "total_R": float(x.sum())}


def _rank_in(draws: np.ndarray, real: float) -> tuple[float, float]:
    """(percentile of `real` among placebo draws, one-sided p = share of draws >= real, +1 smoothed)."""
    d = draws[~np.isnan(draws)]
    if d.size == 0 or math.isnan(real):
        return math.nan, math.nan
    return 100.0 * ((d < real).mean() + 0.5 * (d == real).mean()), (1.0 + (d >= real).sum()) / (d.size + 1.0)


@dataclass
class ArmComparison:
    arm: str
    draws: pl.DataFrame  # one row per placebo draw: draw, n, hit_rate, mean_R, sharpe, total_R
    pooled: dict  # trade_metrics over all usable placebo trades
    percentile: dict  # metric -> percentile of the real value among the draws
    p_value: dict  # metric -> one-sided p (share of draws >= real)
    coverage: float  # share of usable real candidates with at least one usable placebo trade
    same_entry_share: float  # share of placebo trades entering on the same bar as their real candidate
    n_pairs: int
    mean_diff_R: float  # mean over paired candidates of (real R - mean placebo R)
    spa: stats.SPAResult | None  # real (paired per candidate) vs this baseline


def _paired(real: pl.DataFrame, plc: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Real R and mean placebo R per real candidate (those with a placebo), in known_at order."""
    m = plc.group_by("real_id").agg(pl.col("ret_R").mean().alias("plc_R"))
    j = real.join(m, left_on="candidate_id", right_on="real_id").sort("known_at", "candidate_id")
    return j["ret_R"].to_numpy(), j["plc_R"].to_numpy()


def compare_arm(arm: str, real: pl.DataFrame, plc: pl.DataFrame, cfg: BaselineConfig) -> ArmComparison:
    """`real`, `plc`: usable labelled rows (`split_usable`); plc carries real_id and draw."""
    rows = [{"draw": k, **trade_metrics(g["ret_R"].to_numpy())} for (k,), g in
            sorted(plc.partition_by("draw", as_dict=True).items())]
    draws = pl.DataFrame(rows, schema={"draw": pl.Int64, "n": pl.Int64, "hit_rate": pl.Float64, "mean_R": pl.Float64,
                                       "sharpe": pl.Float64, "total_R": pl.Float64})
    rm = trade_metrics(real["ret_R"].to_numpy())
    pct, pv = {}, {}
    for m in METRICS:
        pct[m], pv[m] = _rank_in(draws[m].to_numpy(), rm[m])
    r, b = _paired(real, plc)
    spa = stats.spa_test(r, b, n_boot=cfg.n_boot, seed=cfg.seed) if r.size >= 3 else None
    same = plc.join(real.select(pl.col("candidate_id").alias("real_id"), pl.col("known_at").alias("real_known")),
                    on="real_id")
    return ArmComparison(
        arm, draws, trade_metrics(plc["ret_R"].to_numpy()), pct, pv,
        r.size / real.height if real.height else math.nan,
        float((same["known_at"] == same["real_known"]).mean()) if same.height else math.nan,
        int(r.size), float((r - b).mean()) if r.size else math.nan, spa)


def fold_table(real: pl.DataFrame, plcs: Mapping[str, pl.DataFrame], cfg: BaselineConfig) -> pl.DataFrame:
    """Per walk-forward test window: real vs each baseline (pooled over draws; baseline rows are linked to
    the window by their real candidate). `real` must already be usable (non-null t0/t1, not censored)."""
    if real.height == 0:
        return pl.DataFrame()
    out = []
    folds = list(cv.walk_forward_folds(real, test_span=cfg.test_span, first_test_start=real["t0"].min(), min_train=0))
    fold_of = pl.DataFrame({"real_id": [real["candidate_id"][i] for f in folds for i in f.test],
                            "fold": [f.index for f in folds for _ in f.test]},
                           schema={"real_id": pl.String, "fold": pl.Int64})
    per_arm = {arm: plc.select("real_id", "ret_R").join(fold_of, on="real_id").group_by("fold").agg(
        pl.len().alias("n"), pl.col("ret_R").mean().alias("mean"), (pl.col("ret_R") > 0).mean().alias("hit"))
        .to_dict(as_series=False) for arm, plc in plcs.items()}
    for f in folds:
        test = real[f.test]
        m = trade_metrics(test["ret_R"].to_numpy())
        row = {"fold": f.index, "test_start": f.test_start, "test_end": f.test_end, "n": m["n"],
               "hit_rate": m["hit_rate"], "mean_R": m["mean_R"], "sharpe": m["sharpe"]}
        for arm, d in per_arm.items():
            i = d["fold"].index(f.index) if f.index in d["fold"] else None
            row[f"{arm}_n_per_draw"] = 0.0 if i is None else d["n"][i] / cfg.k_draws
            row[f"{arm}_mean_R"] = math.nan if i is None else d["mean"][i]
            row[f"{arm}_hit_rate"] = math.nan if i is None else d["hit"][i]
        out.append(row)
    return pl.DataFrame(out)


# ---- pre-registered rule statistics (d-d3c6 rules 2-5, amended by d-0c31) --------------------------
ALPHA = 0.05  # d-0c31c
MIN_FOLD_TRADES = 5  # d-0c31c: a fold needs >= 5 real trades to count
FOLD_WIN_THRESHOLD = 0.6  # rule 2: SMC beats random on >= 60% of counted folds
PBO_THRESHOLD = 0.5  # rule 4
ERA_CUT = dt.datetime(2013, 1, 1, tzinfo=dt.timezone.utc)  # rule 5 / d-0c31c, by fold test_start
PREREGISTERED_VARIANTS = ("default_htf_on", "default_htf_off", "minrr1_htf_on", "minrr1_htf_off", "wide_htf_off")


def fold_wins(folds: pl.DataFrame, arm: str, min_n: int = MIN_FOLD_TRADES) -> tuple[int, int, float]:
    """(wins, n_valid, frac): over folds with >= `min_n` real trades and a defined `arm` mean, the number
    where real mean R > the arm's mean R. Folds below `min_n` (or with no placebo trade) do not count
    (dropped = folds.height - n_valid). frac is NaN when no fold counts."""
    col = f"{arm}_mean_R"
    if folds.height == 0 or col not in folds.columns:
        return 0, 0, math.nan
    v = folds.filter((pl.col("n") >= min_n) & pl.col(col).is_not_null() & pl.col(col).is_not_nan())
    wins = v.filter(pl.col("mean_R") > pl.col(col)).height
    return wins, v.height, (wins / v.height if v.height else math.nan)


def era_split(folds: pl.DataFrame, arm: str, *, cut: dt.datetime = ERA_CUT, min_n: int = MIN_FOLD_TRADES) -> dict:
    """Real-minus-`arm` mean R before / from `cut` (by fold test_start), over counted folds, weighted by the
    real trades per fold. same_sign: both eras defined, non-zero and of equal sign (None if either era has no
    counted fold). `real_R_*` is the real mean R of the era (rule 5 read as 'the effect keeps its sign')."""
    col, out = f"{arm}_mean_R", {"cut": cut.isoformat(), "min_n": min_n}
    v = folds.filter(pl.col("n") >= min_n) if folds.height and col in folds.columns else pl.DataFrame()
    if v.height:
        v = v.filter(pl.col(col).is_not_null() & pl.col(col).is_not_nan())
    for name, part in (("pre", v.filter(pl.col("test_start") < cut) if v.height else v),
                       ("post", v.filter(pl.col("test_start") >= cut) if v.height else v)):
        n = int(part["n"].sum()) if part.height else 0
        d = float(((part["mean_R"] - part[col]) * part["n"]).sum() / n) if n else math.nan
        out[name] = {"n_folds": part.height, "n_trades": n, "diff_R": d,
                     "real_R": float((part["mean_R"] * part["n"]).sum() / n) if n else math.nan}
    a, b = out["pre"]["diff_R"], out["post"]["diff_R"]
    out["same_sign"] = None if not (math.isfinite(a) and math.isfinite(b)) else bool(a != 0 and b != 0 and (a > 0) == (b > 0))
    ra, rb = out["pre"]["real_R"], out["post"]["real_R"]
    out["same_sign_real_R"] = None if not (math.isfinite(ra) and math.isfinite(rb)) else bool(ra != 0 and rb != 0 and (ra > 0) == (rb > 0))
    return out


def effective_n(t0s, t1s, grid=None) -> float:
    """Effective number of independent trades = sum of average uniqueness (AFML 4.4, `cv.average_uniqueness`)
    over `grid` (bar ts_close values; default: the union of the trades' own t0/t1). Trades that overlap in
    time share information, so T_eff <= T; this is the T used inside the DSR."""
    t0s, t1s = list(t0s), list(t1s)
    if not t0s:
        return 0.0
    ends = sorted(set(t0s) | set(t1s))
    try:
        u = cv.average_uniqueness(t0s, t1s, list(grid) if grid is not None else ends)
    except ValueError:  # a trade covers no grid point: fall back to the trades' own endpoints
        u = cv.average_uniqueness(t0s, t1s, ends)
    return float(sum(u))


def trial_sharpe_variance(log_path: Path | None = None) -> tuple[float, int]:
    """(cross-trial variance of per-period Sharpe, number of trials with a usable return series) read from the log."""
    srs = [stats.sharpe(t["returns"]) for t in trials.iter_trials(log_path=log_path) if t.get("returns")]
    srs = [x for x in srs if math.isfinite(x)]
    return (float(np.var(srs, ddof=1)) if len(srs) >= 2 else math.nan), len(srs)


@dataclass(frozen=True)
class DSRResult:
    dsr: float  # P(true SR > SR0), i.e. PSR(SR0) with T = t_eff
    sr: float  # per-trade Sharpe of the differential
    sr0: float  # expected max Sharpe over n_trials zero-edge trials
    n: int  # differential observations (trades)
    t_eff: float  # overlap-adjusted observations used in the PSR
    n_trials: int
    sr_variance: float
    sr_variance_source: str  # "log" (cross-trial) or "fallback" (1/(t_eff-1): the null variance of one SR)

    @property
    def passes(self) -> bool:
        return math.isfinite(self.dsr) and self.dsr >= 1.0 - ALPHA


def differential_dsr(diff, n_trials: int, sr_variance: float, t_eff: float | None = None) -> DSRResult:
    """Deflated Sharpe of the per-trade SMC-minus-matched-random differential (d-0c31b).

    Passes when DSR >= 1 - ALPHA. `n_trials` is every logged post-registration trial (P2.5-P2.7).
    `t_eff` (default T = len(diff)) replaces T in the sqrt(T-1) of the PSR: trades overlapping in time are not
    independent observations, so the caller passes `effective_n(...)`. NaN `sr_variance` falls back to the
    one-Sharpe null variance 1/(t_eff-1), which makes SR0 conservative-neutral rather than silently zero."""
    x = np.asarray(diff, dtype=float)
    n = int(x.size)
    nan = DSRResult(math.nan, math.nan, math.nan, n, math.nan, n_trials, math.nan, "n/a")
    if n < 4:
        return nan
    te = float(n if t_eff is None else min(max(t_eff, 2.0), n))
    src = "log"
    if not math.isfinite(sr_variance):
        sr_variance, src = 1.0 / max(te - 1.0, 1.0), "fallback"
    sr = stats.sharpe(x)
    if not math.isfinite(sr):
        return nan
    sk, ku = stats._moments(x)
    sr0 = stats.expected_max_sharpe(max(int(n_trials), 1), sr_variance)
    dsr = stats.probabilistic_sharpe_ratio(sr_benchmark=sr0, sr=sr, n=te, skew=sk, kurtosis=ku)
    return DSRResult(float(dsr), float(sr), float(sr0), n, te, int(n_trials), float(sr_variance), src)


def _clean(x):
    """JSON-safe (log_trial forbids NaN): numpy scalars to python, NaN/inf to None."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


# ---- PBO over the pre-registered variants (rule 4) ----------------------------------------------
@dataclass
class PBOReport:
    pbo: float
    n_variants: int
    n_weeks: int
    n_blocks: int
    n_combinations: int
    names: tuple[str, ...]
    weeks: list  # week start (UTC Monday) per matrix row
    matrix: np.ndarray  # T x N weekly net R (sum of the variant's trade R by exit week)
    per_variant: dict  # name -> {n_trades, mean_R, weekly_sharpe, exclusions}
    logged: list = field(default_factory=list)

    @property
    def passes(self) -> bool:
        return math.isfinite(self.pbo) and self.pbo < PBO_THRESHOLD


def weekly_returns(labelled: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
    """Usable rows -> (week, ret_R summed, n) by UTC week of the trade's exit (t1); plus exclusion counts."""
    usable, excl = split_usable(labelled)
    wk = usable.group_by(pl.col("t1").dt.truncate("1w").alias("week")).agg(
        pl.col("ret_R").sum().alias("ret_R"), pl.len().alias("n")).sort("week")
    return wk, excl


def pbo_variants(variants: Mapping[str, pl.DataFrame], *, n_blocks: int = 16, expected_n: int | None = 5,
                 log_path: Path | None = None, log_variants: bool = False) -> PBOReport:
    """CSCV PBO over per-variant labelled trade frames (already labelled by the pipeline; this never runs
    the generator). Each frame goes through `split_usable`, then trades are binned by UTC week of exit and
    summed in R (net of costs) into one T x N matrix on a COMMON weekly calendar (weeks without trades are 0),
    fed to `stats.pbo_cscv`. `expected_n` (5 pre-registered variants, see PREREGISTERED_VARIANTS) is enforced
    unless None. Variants are normally already logged as one trial each by `run_baselines`; set
    `log_variants` to log each (weekly series as returns) here instead of there."""
    names = tuple(variants)
    if expected_n is not None and len(names) != expected_n:
        raise ValueError(f"expected {expected_n} variants, got {len(names)}: {list(names)}")
    wks, excl = {}, {}
    for k, df in variants.items():
        wks[k], excl[k] = weekly_returns(df)
    lo = min((w["week"].min() for w in wks.values() if w.height), default=None)
    hi = max((w["week"].max() for w in wks.values() if w.height), default=None)
    if lo is None:
        raise ValueError("no usable trades in any variant")
    cal = pl.DataFrame({"week": pl.datetime_range(lo, hi, "1w", time_unit="us", time_zone="UTC", eager=True)})
    cols = [cal.join(w, on="week", how="left")["ret_R"].fill_null(0.0).to_numpy() for w in wks.values()]
    mat = np.column_stack(cols)
    res = stats.pbo_cscv(mat, n_blocks=n_blocks)
    per = {k: {"n_trades": int(wks[k]["n"].sum()) if wks[k].height else 0,
               "mean_R": float(wks[k]["ret_R"].sum() / wks[k]["n"].sum()) if wks[k].height else math.nan,
               "weekly_sharpe": stats.sharpe(mat[:, i]), "exclusions": excl[k]} for i, k in enumerate(names)}
    rep_ = PBOReport(res.pbo, len(names), mat.shape[0], n_blocks, res.n_combinations, names, cal["week"].to_list(),
                     mat, per)
    if log_variants:
        for i, k in enumerate(names):
            rep_.logged.append(trials.log_trial(f"p2_5/variant/{k}", {"variant": k, "bin": "1w", "n_blocks": n_blocks},
                                                folds=None, returns=[float(x) for x in mat[:, i]],
                                                metrics=_clean({**per[k], "pbo": res.pbo}), log_path=log_path))
    return rep_


def render_pbo(rep: PBOReport) -> str:
    """Markdown: the variant grid, PASS/FAIL line for rule 4, and the full weekly bin series."""
    out = ["## Rule 4: PBO across the pre-registered variants (CSCV, weekly net R)", "",
           f"Rule 4 (PBO < {PBO_THRESHOLD}): **{'PASS' if rep.passes else 'FAIL'}** - PBO = {_f(rep.pbo)} over "
           f"{rep.n_variants} variants, {rep.n_weeks} weekly bins, {rep.n_blocks} blocks, {rep.n_combinations} combinations.", "",
           md_table(["variant", "trades", "mean R", "weekly Sharpe"],
                    [[k, v["n_trades"], v["mean_R"], v["weekly_sharpe"]] for k, v in rep.per_variant.items()]), "",
           "Weekly bin series (UTC week start, summed net R per variant):", "", "```csv",
           "week," + ",".join(rep.names)]
    out += [w.date().isoformat() + "," + ",".join(f"{x:.4f}" for x in row) for w, row in zip(rep.weeks, rep.matrix)]
    return "\n".join(out + ["```", ""])


def apply_pbo(res: "BaselineResult", rep: PBOReport) -> None:
    """Fill the rule-4 entry of `res.verdict` from the PBO driver (PBO is cross-variant, not per run)."""
    res.verdict["rule4"] = _clean({"pass": rep.passes, "pbo": rep.pbo, "threshold": PBO_THRESHOLD,
                                   "n_variants": rep.n_variants, "n_weeks": rep.n_weeks})


@dataclass
class BaselineResult:
    cfg: BaselineConfig
    real: dict  # trade_metrics of the usable real trades
    exclusions: dict[str, int]
    consistency: ConsistencyReport | None
    arms: dict[str, ArmComparison]
    spa_flat: stats.SPAResult | None  # real vs always-flat
    folds: pl.DataFrame
    trials: list[dict] = field(default_factory=list)
    n_candidates: int = 0
    verdict: dict = field(default_factory=dict)  # machine-readable rules 2-5 (rule 4 via apply_pbo)
    fold_wins: dict = field(default_factory=dict)  # arm -> {wins, n_valid, dropped, frac}
    era: dict = field(default_factory=dict)  # arm -> era_split
    dsr: DSRResult | None = None
    variant: str | None = None
    diff: np.ndarray | None = None  # rule-2 DSR input: per-trade real minus mean matched-random R (known_at order)
    t_eff: float | None = None  # rule-2 DSR input: overlap-adjusted trade count (effective_n)


PLC_COLS = ("candidate_id", "real_id", "draw", "known_at", "tf", "ret_R")


def label_arm_chunked(gen, bars, s5, cfg: BaselineConfig, costs, chunk: int) -> pl.DataFrame:
    """Label a placebo arm `chunk` draws at a time (`gen(range) -> frame`) and keep only usable rows with the
    columns downstream needs. Labelling is per row, so the result equals the unchunked one; memory is bounded
    by the chunk (the unchunked frame is ~5.5 GB per arm at N=20k, k=200)."""
    parts = []
    for a in range(0, cfg.k_draws, max(1, chunk)):
        g = gen(range(a, min(a + chunk, cfg.k_draws)))
        if g.height:
            parts.append(split_usable(label_set(g, bars, s5, cfg, costs))[0].select(PLC_COLS))
    return pl.concat(parts) if parts else pl.DataFrame(schema={
        "candidate_id": pl.String, "real_id": pl.String, "draw": pl.Int64, "known_at": UTC_US, "tf": pl.String, "ret_R": pl.Float64})


def _grid(bars, tfs) -> list:
    ts = [_bars_for(bars, tf)["ts_close"] for tf in tfs]
    return pl.concat(ts).unique().sort().to_list()


def run_baselines(candidates: pl.DataFrame, bars, s5: pl.DataFrame | None, cfg: BaselineConfig, costs=None, *,
                  session_features: pl.DataFrame | Mapping[str, pl.DataFrame] | None,
                  setup_params: Mapping | None = None, log_path: Path | None = None, engine_check: bool = True,
                  tol_R: float = 1e-6, time_tol_R: float = 1e-6, variant: str | None = None,
                  draw_chunk: int = 25) -> BaselineResult:
    """Rule-only SMC vs matched random entries vs placebo zones, net of costs; logs ONE trial (the variant).

    `candidates`: the P2.3 schema (zone_*, s3_at needed for the placebo-zone arm). `setup_params`: the
    generator's `SetupParams.as_dict()`; stored in the trial and CHECKED against `cfg` (`check_setup_agreement`;
    build cfg with `BaselineConfig.from_setup`). `variant` names the variant in the trial params.
    `session_features`: gate features for BOTH placebo arms (required; None disables the gates).
    The placebo arms are comparisons, not variants: they are not logged as trials (their summary rides in the
    variant trial's metrics). The rule-2 DSR counts every trial in the log (`log_path=None`: the project log),
    this run's included. `draw_chunk` bounds memory only; it never changes results.
    Rules 2, 3, 5 are evaluated here into `res.verdict`; rule 4 needs all variants (`pbo_variants`, `apply_pbo`)."""
    check_candidates(candidates)
    if setup_params is not None:
        check_setup_agreement(cfg, setup_params, candidates)
    lab = label_set(candidates, bars, s5, cfg, costs)
    real, excl = split_usable(lab)
    cons = (check_label_engine(lab, bars, s5, cfg, costs, tol_R=tol_R, time_tol_R=time_tol_R)
            if engine_check else None)
    rc = real.select(candidates.columns)
    gens = {"random_entry": lambda d: matched_random_entries(rc, bars, cfg, candidates,
                                                             session_features=session_features, draws=d),
            "placebo_zone": lambda d: placebo_zone_entries(rc, bars, cfg, session_features=session_features, draws=d)}
    plcs = {a: label_arm_chunked(g, bars, s5, cfg, costs, draw_chunk) for a, g in gens.items()}
    arms = {a: compare_arm(a, real, plcs[a], cfg) for a in ARMS}
    r = real.sort("known_at", "candidate_id")["ret_R"].to_numpy()
    flat = stats.spa_test(r, None, n_boot=cfg.n_boot, seed=cfg.seed) if r.size >= 3 else None
    folds = fold_table(real, plcs, cfg)
    res = BaselineResult(cfg, trade_metrics(r), excl, cons, arms, flat, folds, n_candidates=candidates.height,
                         variant=variant)
    fold_ids = folds["fold"].to_list() if folds.height else []
    base = {**cfg.as_dict(), "setup": dict(setup_params) if setup_params else None, "n_candidates": candidates.height,
            "variant": variant}
    met = {**res.real, "exclusions": excl, "arms": {a: _clean({
        "pooled": ac.pooled, "percentile": ac.percentile, "p_value": ac.p_value, "coverage": ac.coverage,
        "mean_diff_R": ac.mean_diff_R, "spa_p_consistent": ac.spa.p_consistent if ac.spa else None})
        for a, ac in arms.items()}}
    res.trials.append(trials.log_trial("p2_5/rule_only", _clean({**base, "arm": "rule_only"}), folds=fold_ids,
                                       returns=[float(x) for x in r], metrics=_clean(met), log_path=log_path))
    _evaluate_rules(res, real, plcs, bars, candidates, log_path)
    return res


def _evaluate_rules(res: BaselineResult, real: pl.DataFrame, plcs, bars, candidates, log_path) -> None:
    """Fill fold_wins / era / dsr and the machine-readable verdict (rules 2, 3, 5; rule 4 pending)."""
    for a in ARMS:
        w, n, fr = fold_wins(res.folds, a)
        res.fold_wins[a] = {"wins": w, "n_valid": n, "dropped": (res.folds.height if res.folds.height else 0) - n,
                            "frac": fr, "threshold": FOLD_WIN_THRESHOLD, "min_n": MIN_FOLD_TRADES}
        res.era[a] = era_split(res.folds, a)
    j = real.join(plcs["random_entry"].group_by("real_id").agg(pl.col("ret_R").mean().alias("plc_R")),
                  left_on="candidate_id", right_on="real_id").sort("known_at", "candidate_id")
    diff = (j["ret_R"] - j["plc_R"]).to_numpy()
    te = effective_n(j["t0"].to_list(), j["t1"].to_list(), _grid(bars, candidates["tf"].unique().to_list())) if j.height else 0.0
    n_trials = trials.count_trials(log_path=log_path)
    var, _ = trial_sharpe_variance(log_path)
    res.diff, res.t_eff = diff, te  # so the Gate 2 aggregator can recompute the DSR with the final N / variance
    res.dsr = differential_dsr(diff, n_trials, var, te)
    fw, d = res.fold_wins["random_entry"], res.dsr
    ok2 = bool(fw["n_valid"] > 0 and fw["frac"] >= FOLD_WIN_THRESHOLD and d.passes)
    z = res.arms["placebo_zone"]
    p3 = z.spa.p_consistent if z.spa else math.nan
    ok3 = bool(math.isfinite(p3) and p3 < ALPHA and z.mean_diff_R > 0)
    e = res.era["random_entry"]
    res.verdict = _clean({
        "rule2": {"pass": ok2, "fold_wins": fw, "dsr": d.dsr, "dsr_threshold": 1 - ALPHA, "sr": d.sr, "sr0": d.sr0,
                  "n_pairs": d.n, "t_eff": d.t_eff, "n_trials": d.n_trials, "sr_variance": d.sr_variance,
                  "sr_variance_source": d.sr_variance_source},
        "rule3": {"pass": ok3, "spa_p_consistent": p3, "alpha": ALPHA, "mean_diff_R": z.mean_diff_R,
                  "fold_wins": res.fold_wins["placebo_zone"]},
        "rule4": {"pass": None, "pbo": None, "threshold": PBO_THRESHOLD, "note": "needs pbo_variants/apply_pbo"},
        "rule5": {"pass": e["same_sign"], "era": e, "era_vs_placebo_zone": res.era["placebo_zone"]}})


# ---- report --------------------------------------------------------------------------------------
def _f(x, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    if not isinstance(x, (float, np.floating)):
        return str(x)
    if x == int(x) and abs(x) >= 1:
        return str(int(x))
    return f"{x:.0e}" if 0 < abs(x) < 0.01 else f"{x:.{nd}f}"


def md_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_f(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _pf(ok) -> str:
    return "NOT RUN" if ok is None else ("PASS" if ok else "FAIL")


def rule_lines(res: BaselineResult) -> list[str]:
    v = res.verdict
    if not v:
        return []
    r2, r3, r4, r5 = v["rule2"], v["rule3"], v["rule4"], v["rule5"]
    fw = r2["fold_wins"]
    e = r5["era"]
    return [
        f"Rule 2 (SMC beats random entries on >= {FOLD_WIN_THRESHOLD:.0%} of folds with >= {MIN_FOLD_TRADES} trades, "
        f"and Deflated Sharpe of the SMC-minus-random differential >= {1 - ALPHA:.2f}): **{_pf(r2['pass'])}** - folds "
        f"{fw['wins']}/{fw['n_valid']} won ({_f(fw['frac'])}), {fw['dropped']} dropped for < {MIN_FOLD_TRADES} trades; "
        f"DSR {_f(r2['dsr'])} (N = {r2['n_trials']} logged trials, T_eff {_f(r2['t_eff'])} of {r2['n_pairs']} pairs, "
        f"SR0 {_f(r2['sr0'])}, SR variance from {r2['sr_variance_source']}).",
        f"Rule 3 (SMC zones beat matched random zones, SPA p < {ALPHA:.0%}): **{_pf(r3['pass'])}** - p {_f(r3['spa_p_consistent'])}, "
        f"mean diff {_f(r3['mean_diff_R'])} R.",
        f"Rule 4 (PBO < {PBO_THRESHOLD}): **{_pf(r4['pass'])}** - PBO {_f(r4['pbo'])}"
        + ("" if r4["pass"] is not None else " (cross-variant statistic; run pbo_variants and apply_pbo)") + ".",
        f"Rule 5 (same sign of real-minus-random before / from {e['cut'][:10]}, by fold test_start): **{_pf(r5['pass'])}** - "
        f"pre {_f(e['pre']['diff_R'])} R over {e['pre']['n_folds']} folds, post {_f(e['post']['diff_R'])} R over "
        f"{e['post']['n_folds']} folds; real mean R pre {_f(e['pre']['real_R'])} / post {_f(e['post']['real_R'])}.", ""]


def render_report(res: BaselineResult, title: str = "P2.5 baselines (net of costs)",
                  pbo: PBOReport | None = None) -> str:
    """Markdown report. Every metric is per trade in R, net of spread, slippage and commission."""
    cfg, out = res.cfg, [f"# {title}", ""]
    out += ["## Configuration", "", md_table(["parameter", "value"], [[k, "(from candidates)" if v is None else v]
                                                           for k, v in cfg.as_dict().items()]), ""]
    if pbo is not None:
        apply_pbo(res, pbo)
    out += ["## Pre-registered rules (d-d3c6 / d-0c31)", "", *rule_lines(res)]
    out += [f"Candidates in: {res.n_candidates}. Excluded before any metric (exclusive, in this order):", "",
            md_table(["reason", "rows"], [[k, v] for k, v in res.exclusions.items()]), ""]
    c = res.consistency
    out += ["Label vs engine consistency: " + ("not run" if c is None else
            f"{'OK' if c.ok else 'MISMATCH'}; compared {c.n_compared} ({c.n_barrier} barrier, {c.n_time} time), "
            f"{c.n_rejected} entry_beyond_barrier rejected, {c.n_weekend_skipped} weekend exits skipped (engine has none); max |dR| barrier {c.max_abs_dR_barrier:.2e}, "
            f"time {c.max_abs_dR_time:.2e}"), ""]
    rows = [["real (rule-only SMC)", res.real["n"], res.real["hit_rate"], res.real["mean_R"], res.real["sharpe"]]]
    for a, ac in res.arms.items():
        d = ac.draws
        rows.append([f"{a} (mean over {d.height} draws)", d["n"].mean() if d.height else math.nan,
                     d["hit_rate"].mean() if d.height else math.nan, d["mean_R"].mean() if d.height else math.nan,
                     d["sharpe"].mean() if d.height else math.nan])
    out += ["## Net-of-cost metrics", "", md_table(["arm", "n trades (per draw)", "hit rate", "mean R", "Sharpe/trade"], rows), ""]
    rows = []
    for a, ac in res.arms.items():
        for m in METRICS:
            d = ac.draws[m].drop_nulls().drop_nans()
            lo, hi = (d.quantile(0.05), d.quantile(0.95)) if d.len() else (math.nan, math.nan)
            rows.append([a, m, res.real[m], f"{_f(lo)} .. {_f(hi)}", ac.percentile[m], ac.p_value[m]])
    out += ["## Real vs placebo draws", "", "Percentile of the real value among the per-draw values; p = share of draws >= real "
            "(smoothed). Draws are on different trade subsets for placebo_zone (not every zone is tapped).", "",
            md_table(["baseline", "metric", "real", "placebo p5 .. p95", "real percentile", "one-sided p"], rows), ""]
    rows = [[f"real vs {a}", ac.n_pairs, ac.mean_diff_R, *(_spa_cells(ac.spa))] for a, ac in res.arms.items()]
    rows.append(["real vs always-flat", res.real["n"], res.real["mean_R"], *_spa_cells(res.spa_flat)])
    out += ["## SPA (Hansen), per-trade R", "", "Real paired per candidate with the mean of its placebo trades.", "",
            md_table(["comparison", "pairs", "mean diff R", "statistic", "p lower", "p consistent", "p upper"], rows), ""]
    rows = [[a, ac.coverage, ac.same_entry_share] for a, ac in res.arms.items()]
    out += ["## Placebo coverage", "", md_table(["baseline", "real candidates with a placebo", "placebo entering on the real bar"], rows), ""]
    if res.folds.height:
        cols = ["fold", "test_start", "n", "hit_rate", "mean_R", "sharpe"] + [c for c in res.folds.columns
                                                                            if c.endswith(("_mean_R", "_n_per_draw")) and c != "mean_R"]
        out += ["## Per fold (walk-forward test windows)", "",
                md_table(cols, [[r[c] if c != "test_start" else r[c].date().isoformat() for c in cols]
                                for r in res.folds.iter_rows(named=True)]), ""]
    out += ["Trials logged: " + ", ".join(t["trial_id"][:8] for t in res.trials), ""]
    if pbo is not None:
        out.append(render_pbo(pbo))
    return "\n".join(out)


def _spa_cells(spa) -> list:
    return [math.nan] * 4 if spa is None else [spa.statistic, spa.p_lower, spa.p_consistent, spa.p_upper]


def write_report(res: BaselineResult, path: Path, title: str = "P2.5 baselines (net of costs)",
                 pbo: PBOReport | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(res, title, pbo), encoding="utf-8")
    return path


# ---- CLI (REAL-DATA RUN: launched by the lead after Gate 1; never run during development) ---------
def build_parser():
    import argparse

    p = argparse.ArgumentParser(prog="python -m tcn_alpha.research.baselines", description=__doc__.split("\n")[0])
    p.add_argument("--candidates", type=Path, required=True, help="parquet of P2.3 candidates")
    p.add_argument("--horizon", type=int, required=True, help="vertical barrier in entry-TF bars")
    p.add_argument("--w2", type=int, default=None, help="placebo-zone S4 window (default 24); with --setup-params it is taken from W2 and a different value is an error")
    p.add_argument("--variant", default=None, help="variant name stored in the trial")
    p.add_argument("--k-draws", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exclude-bars", type=int, default=12)
    p.add_argument("--test-span-days", type=int, default=90)
    p.add_argument("--start", default="2010-01-01", help="UTC date, development window start")
    p.add_argument("--end", default="2022-01-01", help="UTC date, exclusive; the guard blocks sealed data")
    p.add_argument("--setup-params", type=Path, help="JSON of SetupParams.as_dict(), stored in every trial")
    p.add_argument("--log-path", type=Path, help="trial log (default: the project log)")
    p.add_argument("--no-engine", action="store_true", help="skip the label-vs-engine replay (slow on real data)")
    p.add_argument("--time-tol-R", type=float, default=1e-6,
                   help="time-exit R tolerance; needs labels that exit at the next open (fix/label-time-exit)")
    p.add_argument("--out", type=Path, default=Path("reports/baselines/report.md"))
    return p


def main(argv: list[str] | None = None) -> int:
    import json

    from tcn_alpha import config
    from tcn_alpha.backtest.costs import CostModel
    from tcn_alpha.backtest.engine import load_data

    a = build_parser().parse_args(argv)
    utc = dt.timezone.utc
    start, end = (dt.datetime.fromisoformat(x).replace(tzinfo=utc) for x in (a.start, a.end))
    cands = pl.read_parquet(a.candidates).filter((pl.col("known_at") >= start) & (pl.col("known_at") < end))
    bars, s5 = {}, None
    for tf in cands["tf"].unique():
        bars[tf], s5_tf = load_data("EUR_USD", tf, start, end, "development")
        s5 = s5_tf if s5 is None else s5
    setup = json.loads(a.setup_params.read_text()) if a.setup_params else None
    kw = dict(k_draws=a.k_draws, seed=a.seed, exclude_bars=a.exclude_bars, test_span=dt.timedelta(days=a.test_span_days))
    if setup is not None:
        if a.w2 is not None and a.w2 != setup["W2"]:
            raise SystemExit(f"--w2 {a.w2} disagrees with setup W2 {setup['W2']}")
        cfg = BaselineConfig.from_setup(setup, a.horizon, **kw)
    else:
        cfg = BaselineConfig(horizon=a.horizon, w2_bars=a.w2 or 24, **kw)
    from tcn_alpha.data import news

    events = news.load_events()  # shipped schedule, same default as CostModel.from_data_root
    gates = {tf: session_gate_features(b, tf, events) for tf, b in bars.items()}
    res = run_baselines(cands, bars, s5, cfg, CostModel.from_data_root(config.data_dir()),
                        session_features=gates, setup_params=setup,
                        log_path=a.log_path, engine_check=not a.no_engine, time_tol_R=a.time_tol_R, variant=a.variant)
    print(write_report(res, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
