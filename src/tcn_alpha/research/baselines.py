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

Exclusions before any metric (counted, in this order): `warmup`, null t0/t1, `censored`,
`entry_beyond_barrier`. Metrics are per trade in R net of spread, slippage and commission.
Consistency: the engine (`backtest.engine.run_backtest`) replays the same candidates; its time exits
fill at the NEXT bar open (an order submitted on bar iv fills on iv+1), the label exits at bar iv's
close, so they agree exactly only without an open/close gap (see `check_label_engine`).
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
                         session_features: pl.DataFrame | Mapping[str, pl.DataFrame] | None) -> pl.DataFrame:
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
    Pass None explicitly to disable both gates (then the placebo arm gets entries the real arm is denied)."""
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
        n = len(A.close_us)
        feats = session_features if session_features is None or isinstance(session_features, pl.DataFrame) \
            else session_features[tf]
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
            for k, dl in enumerate(rng.choice(np.asarray(deltas[d]), size=cfg.k_draws)):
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
    folds = cv.walk_forward_folds(real, test_span=cfg.test_span, first_test_start=real["t0"].min(), min_train=0)
    for f in folds:
        test = real[f.test]
        ids = test["candidate_id"]
        m = trade_metrics(test["ret_R"].to_numpy())
        row = {"fold": f.index, "test_start": f.test_start, "test_end": f.test_end, "n": m["n"],
               "hit_rate": m["hit_rate"], "mean_R": m["mean_R"], "sharpe": m["sharpe"]}
        for arm, plc in plcs.items():
            pm = trade_metrics(plc.filter(pl.col("real_id").is_in(ids.to_list()))["ret_R"].to_numpy())
            row[f"{arm}_n_per_draw"] = pm["n"] / cfg.k_draws
            row[f"{arm}_mean_R"] = pm["mean_R"]
            row[f"{arm}_hit_rate"] = pm["hit_rate"]
        out.append(row)
    return pl.DataFrame(out)


def _clean(x):
    """JSON-safe (log_trial forbids NaN): numpy scalars to python, NaN/inf to None."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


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


def run_baselines(candidates: pl.DataFrame, bars, s5: pl.DataFrame | None, cfg: BaselineConfig, costs=None, *,
                  session_features: pl.DataFrame | Mapping[str, pl.DataFrame] | None,
                  setup_params: Mapping | None = None, log_path: Path | None = None, engine_check: bool = True,
                  tol_R: float = 1e-6, time_tol_R: float = 1e-6) -> BaselineResult:
    """Rule-only SMC vs matched random entries vs placebo zones, net of costs; logs one trial per arm.

    `candidates`: the P2.3 schema (zone_*, s3_at needed for the placebo-zone arm). `setup_params`: the
    generator's `SetupParams.as_dict()`, stored in every trial so setup variants stay distinguishable.
    `session_features`: gate features for the placebo zones (required; None disables the gates).
    `log_path=None` appends to the project trial log (real runs); tests pass a temp path."""
    check_candidates(candidates)
    lab = label_set(candidates, bars, s5, cfg, costs)
    real, excl = split_usable(lab)
    cons = (check_label_engine(lab, bars, s5, cfg, costs, tol_R=tol_R, time_tol_R=time_tol_R)
            if engine_check else None)
    gens = {"random_entry": matched_random_entries(real.select(candidates.columns), bars, cfg, candidates),
            "placebo_zone": placebo_zone_entries(real.select(candidates.columns), bars, cfg,
                                           session_features=session_features)}
    plcs = {a: split_usable(label_set(g, bars, s5, cfg, costs))[0] if g.height else None for a, g in gens.items()}
    plcs = {a: p if p is not None else pl.DataFrame(schema={**lab.schema, "real_id": pl.String, "draw": pl.Int64})
            for a, p in plcs.items()}
    arms = {a: compare_arm(a, real, plcs[a], cfg) for a in ARMS}
    r = real.sort("known_at", "candidate_id")["ret_R"].to_numpy()
    flat = stats.spa_test(r, None, n_boot=cfg.n_boot, seed=cfg.seed) if r.size >= 3 else None
    folds = fold_table(real, plcs, cfg)
    res = BaselineResult(cfg, trade_metrics(r), excl, cons, arms, flat, folds, n_candidates=candidates.height)
    fold_ids = folds["fold"].to_list() if folds.height else []
    base = {**cfg.as_dict(), "setup": dict(setup_params) if setup_params else None, "n_candidates": candidates.height}
    series = {"rule_only": r}
    for a in ARMS:
        _, b = _paired(real, plcs[a])
        series[a] = b
    for arm, ret in series.items():
        a = arms.get(arm)
        met = {**(res.real if a is None else a.pooled), "exclusions": excl,
               **({} if a is None else {"percentile": a.percentile, "p_value": a.p_value, "coverage": a.coverage,
                                        "spa_p_consistent": a.spa.p_consistent if a.spa else None})}
        res.trials.append(trials.log_trial(f"p2_5/{arm}", _clean({**base, "arm": arm}), folds=fold_ids,
                                           returns=[float(x) for x in ret], metrics=_clean(met),
                                           log_path=log_path))
    return res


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


def render_report(res: BaselineResult, title: str = "P2.5 baselines (net of costs)") -> str:
    """Markdown report. Every metric is per trade in R, net of spread, slippage and commission."""
    cfg, out = res.cfg, [f"# {title}", ""]
    out += ["## Configuration", "", md_table(["parameter", "value"], [[k, "(from candidates)" if v is None else v]
                                                           for k, v in cfg.as_dict().items()]), ""]
    out += [f"Candidates in: {res.n_candidates}. Excluded before any metric (exclusive, in this order):", "",
            md_table(["reason", "rows"], [[k, v] for k, v in res.exclusions.items()]), ""]
    c = res.consistency
    out += ["Label vs engine consistency: " + ("not run" if c is None else
            f"{'OK' if c.ok else 'MISMATCH'}; compared {c.n_compared} ({c.n_barrier} barrier, {c.n_time} time), "
            f"{c.n_rejected} entry_beyond_barrier rejected; max |dR| barrier {c.max_abs_dR_barrier:.2e}, "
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
    return "\n".join(out)


def _spa_cells(spa) -> list:
    return [math.nan] * 4 if spa is None else [spa.statistic, spa.p_lower, spa.p_consistent, spa.p_upper]


def write_report(res: BaselineResult, path: Path, title: str = "P2.5 baselines (net of costs)") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(res, title), encoding="utf-8")
    return path


# ---- CLI (REAL-DATA RUN: launched by the lead after Gate 1; never run during development) ---------
def build_parser():
    import argparse

    p = argparse.ArgumentParser(prog="python -m tcn_alpha.research.baselines", description=__doc__.split("\n")[0])
    p.add_argument("--candidates", type=Path, required=True, help="parquet of P2.3 candidates")
    p.add_argument("--horizon", type=int, required=True, help="vertical barrier in entry-TF bars")
    p.add_argument("--w2", type=int, default=24, help="placebo-zone S4 window; use the generator's W2")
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
    cfg = BaselineConfig(horizon=a.horizon, k_draws=a.k_draws, seed=a.seed, exclude_bars=a.exclude_bars,
                         w2_bars=a.w2, test_span=dt.timedelta(days=a.test_span_days))
    from tcn_alpha.data import news

    events = news.load_events()  # shipped schedule, same default as CostModel.from_data_root
    gates = {tf: session_gate_features(b, tf, events) for tf, b in bars.items()}
    setup = json.loads(a.setup_params.read_text()) if a.setup_params else None
    res = run_baselines(cands, bars, s5, cfg, CostModel.from_data_root(config.data_dir()),
                        session_features=gates, setup_params=setup,
                        log_path=a.log_path, engine_check=not a.no_engine, time_tol_R=a.time_tol_R)
    print(write_report(res, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
