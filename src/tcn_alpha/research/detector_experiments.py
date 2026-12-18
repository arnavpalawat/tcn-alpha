"""P2.6 detector-level experiments (docs/smc-spec.md §10 experiments 2, 4, 6), net of costs and against placebo.

  2. round numbers : reaction after a close-crossing of a 00/50 level vs a placebo grid (Osler design)
  4. sweep rates   : wick / failed-breakout / held-breakout base rates, then forward return per class, real vs placebo
  6. displacement  : forward return after a displacement bar vs matched non-displacement bars

SYNTHETIC-ONLY UNTIL GATE 1. Every function takes its data as arguments (bars frame, events/updates frames, a cost
callable). Nothing here reads data/. Only `main` (never run before G1) touches the real stores, via lazy imports.

Measurements (all signed in the experiment's trade direction, entry at the close of the signal bar):
  gross_pips  mid-to-mid move over h bars (the Osler quantity)
  exec_pips   executable move: long buys the ask and sells the bid, short the reverse (spread actually paid)
  net_pips    gross_pips minus `cost_fn(entry_ts)`, the cost model's expected round trip (spread + slippage + commission).
              Do not combine exec_pips with the model cost (that double counts the spread).
  gross_atr   gross move over ATR[t-1] at entry;  mfe_pips  best excursion within h bars (mid extremes)
  hit_target / bars_to_target  reached `target_pips` (default 5) within h bars, and how fast (NaN if not)
Uncertainty: cluster bootstrap over UTC days (windows of one day overlap and share volatility), seeded.
Every compared configuration is appended to the trial log (`validation.trials.log_trial`) at an EXPLICIT path only:
logging without `log_path` raises (never the default trial log implicitly); rehearsals use `scratch_log_path`.

Gate 2 amendment d-0c31 additions
  S1 era split : every comparison row carries `diff_pre` / `diff_post` (point estimates split at 2013-01-01 UTC by
                 entry time) and `same_sign` (the two era effects have the same sign; NaN if an era is empty).
  S2 BH q      : `q` = Benjamini-Hochberg q-value over each (experiment, baseline) family of comparison rows
                 (all keys, horizons and metrics of that experiment are the family). `n_boot` defaults to 20000 (final runs).
  S3 strata    : sweep real-vs-placebo is stratified by sweep session x depth (placebo reweighted to the real stratum mix);
                 the round-number placebo grid has the SAME line spacing as the real families (equal visit rate).
The P2.6 time / volatility pivot experiment lives in `tcn_alpha.research.time_vol`.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from tcn_alpha.smc.indicators import ATR
from tcn_alpha.smc.registry import SESSIONS
from tcn_alpha.validation import trials

PIP = 0.0001
N_BOOT_DEFAULT = 20_000  # final-run bootstrap size (d-0c31); tests pass a small n_boot explicitly
ERA_CUT = dt.datetime(2013, 1, 1, tzinfo=dt.timezone.utc)  # data-era break (d-d3c6 #5), by entry time
CostFn = Callable[[dt.datetime], float]  # entry timestamp -> expected round-trip cost in pips
METRICS = ("gross_pips", "exec_pips", "net_pips", "gross_atr", "mfe_pips", "hit_target")
PRIMARY_METRICS = ("gross_pips", "exec_pips", "net_pips", "gross_atr")

# ---------------------------------------------------------------------------------------------------------------
# Every column-name / attrs-key assumption about the detector tables lives here (contracts are still moving).
# Merged-breach fields are read as `primary_*` first, falling back to the legacy name.
EV_ID, EV_TYPE, EV_KNOWN, EV_DIR, EV_ATTRS = "event_id", "type", "known_at", "direction", "attrs"
UP_ID, UP_KNOWN, UP_CHANGES = "event_id", "known_at", "changes"
SWEEP_TYPE, DISP_TYPE = "sweep_breach", "displacement"
LEVEL_TYPE_KEYS = ("primary_level_type", "level_type")
GROUP_KEYS = ("primary_group", "group")
SOURCE_GROUPS_KEY = "groups"  # merged breach: every source level's group (any sequence)
PENETRATION_KEYS = ("primary_penetration_atr", "penetration_atr")
CLASS_KEY = "resolved_class"
CLASSES = ("wick_sweep", "failed_breakout", "held_breakout")
PLACEBO = "placebo"
B_TS, B_MID_H, B_MID_L, B_MID_C, B_BID_C, B_ASK_C, B_MID_O = (
    "ts_close", "mid_h", "mid_l", "mid_c", "bid_c", "ask_c", "mid_o")


def scratch_log_path(out_dir: Path) -> Path:
    """Trial log for rehearsals / dry runs. Never the real log, so it can never inflate the deflation N."""
    return Path(out_dir) / "scratch" / "trials_scratch.jsonl"


def constant_cost(pips: float) -> CostFn:
    """Flat round-trip cost (tests, sensitivity). The real run uses `model_cost(CostModel)`."""
    return lambda ts: float(pips)


def model_cost(model) -> CostFn:
    """`backtest.costs.CostModel.round_trip_pips` as a cost callable."""
    return model.round_trip_pips


def first_key(d: Mapping, keys: Sequence[str], default=None):
    """First key of `keys` present in `d` with a non-None value (primary_* before legacy)."""
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    return default


def session_expr(col: str = B_TS) -> pl.Expr:
    """Session label of a bar close, same convention as the registry (start < ts_close_ny <= end), else 'other'."""
    loc = pl.col(col).dt.convert_time_zone("America/New_York")
    m = loc.dt.hour().cast(pl.Int32) * 60 + loc.dt.minute() + (loc.dt.second() > 0).cast(pl.Int32)
    m = pl.when(m == 0).then(24 * 60).otherwise(m)
    out = pl.lit("other")
    for name, (a, b) in reversed(list(SESSIONS.items())):
        out = pl.when((m > a) & (m <= b)).then(pl.lit(name)).otherwise(out)
    return out


def atr_prev_series(mid_h: np.ndarray, mid_l: np.ndarray, mid_c: np.ndarray, n: int = 14) -> np.ndarray:
    """ATR[t-1] per bar (value known BEFORE bar t is fed), NaN during warm-up; same ATR as the detectors."""
    atr, out = ATR(n), np.full(len(mid_c), np.nan)
    for i in range(len(mid_c)):
        if atr.value is not None:
            out[i] = atr.value
        atr.update(float(mid_h[i]), float(mid_l[i]), float(mid_c[i]))
    return out


@dataclass(frozen=True)
class BarArrays:
    ts: list  # tz-aware datetimes, bar close
    day: np.ndarray  # integer UTC day of the close, the bootstrap cluster id
    mid_o: np.ndarray
    mid_h: np.ndarray
    mid_l: np.ndarray
    mid_c: np.ndarray
    bid_c: np.ndarray
    ask_c: np.ndarray
    atr_prev: np.ndarray
    session: np.ndarray
    step_s: float  # median bar spacing in seconds

    @classmethod
    def from_frame(cls, bars: pl.DataFrame, atr_n: int = 14) -> BarArrays:
        b = bars.sort(B_TS)
        if b.height < 3:
            raise ValueError("need at least 3 bars")
        f = lambda c: b[c].to_numpy().astype(float)  # noqa: E731
        ts = b[B_TS]
        step = float(np.median(np.diff(ts.to_numpy().astype("datetime64[s]").astype(np.int64))))
        return cls(ts.to_list(), ts.dt.epoch("d").to_numpy().astype(np.int64), f(B_MID_O), f(B_MID_H), f(B_MID_L),
                   f(B_MID_C), f(B_BID_C), f(B_ASK_C), atr_prev_series(f(B_MID_H), f(B_MID_L), f(B_MID_C), atr_n),
                   b.select(session_expr().alias("s"))["s"].to_numpy(), step)

    def __len__(self) -> int:
        return len(self.mid_c)


def forward_returns(ba: BarArrays, idx: Sequence[int], direction: Sequence[int], horizons: Sequence[int],
                    cost_fn: CostFn, *, target_pips: float = 5.0, max_span_mult: float = 2.0,
                    pip: float = PIP) -> pl.DataFrame:
    """Long table, one row per (signal, horizon): signal bar `idx` (entry at its close, in `direction` +1/-1).

    Rows are dropped when the horizon runs past the data or spans a gap (close-to-close time > max_span_mult * h *
    median bar step, e.g. a weekend). Columns: sig (position in `idx`), idx, horizon, direction, day, session,
    post2013 (entry time >= ERA_CUT), atr_prev, + METRICS + bars_to_target.
    """
    ix, d = np.asarray(idx, dtype=np.int64), np.asarray(direction, dtype=np.int64)
    if len(ix) != len(d) or (len(d) and not np.isin(d, (-1, 1)).all()):
        raise ValueError("idx/direction must match and direction must be +1/-1")
    n, frames = len(ba), []
    cost = np.array([cost_fn(ba.ts[i]) for i in ix], dtype=float)
    ts_ns = np.array([t.timestamp() for t in ba.ts])
    cut = ERA_CUT.timestamp()
    for h in horizons:
        ok = ix + h < n
        sel = np.flatnonzero(ok)
        i, dd, j = ix[sel], d[sel], ix[sel] + h
        span_ok = (ts_ns[j] - ts_ns[i]) <= max_span_mult * h * ba.step_s
        sel, i, dd, j = sel[span_ok], i[span_ok], dd[span_ok], j[span_ok]
        if not len(i):
            continue
        entry = ba.mid_c[i]
        gross = dd * (ba.mid_c[j] - entry) / pip
        ex = np.where(dd > 0, ba.bid_c[j] - ba.ask_c[i], ba.bid_c[i] - ba.ask_c[j]) / pip
        win = np.arange(1, h + 1)[None, :] + i[:, None]  # bars i+1..i+h
        exc = np.where(dd[:, None] > 0, ba.mid_h[win] - entry[:, None], entry[:, None] - ba.mid_l[win]) / pip
        best = np.maximum.accumulate(exc, axis=1)
        hit_any = best[:, -1] >= target_pips
        btt = np.where(hit_any, (best >= target_pips).argmax(axis=1) + 1, np.nan)
        atr = ba.atr_prev[i]
        frames.append(pl.DataFrame({
            "sig": sel, "idx": i, "horizon": np.full(len(i), h), "direction": dd, "day": ba.day[i],
            "session": ba.session[i], "post2013": ts_ns[i] >= cut, "atr_prev": atr, "gross_pips": gross, "exec_pips": ex,
            "net_pips": gross - cost[sel], "gross_atr": np.where(atr > 0, gross * pip / atr, np.nan),
            "mfe_pips": exc.max(axis=1), "hit_target": hit_any.astype(float), "bars_to_target": btt}))
    schema = {"sig": pl.Int64, "idx": pl.Int64, "horizon": pl.Int64, "direction": pl.Int64, "day": pl.Int64,
              "session": pl.String, "post2013": pl.Boolean, "atr_prev": pl.Float64, **{m: pl.Float64 for m in METRICS}, "bars_to_target": pl.Float64}
    return pl.concat(frames) if frames else pl.DataFrame(schema=schema)


# ---------------------------------------------------------------------------------------------------------------
# cluster bootstrap

def _cluster_stats(vals: np.ndarray, cl: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-cluster (sum of w*v, sum of w); w=None means unit weights."""
    _, inv = np.unique(cl, return_inverse=True)
    w = np.ones(len(vals)) if w is None else w
    return np.bincount(inv, weights=vals * w), np.bincount(inv, weights=w)


def _resampled_means(vals: np.ndarray, cl: np.ndarray, n_boot: int, rng: np.random.Generator,
                     w: np.ndarray | None = None) -> np.ndarray:
    s, c = _cluster_stats(vals, cl, w)
    k, out = len(s), np.empty(n_boot)
    for a in range(0, n_boot, 500):
        pick = rng.integers(0, k, size=(min(500, n_boot - a), k))
        out[a:a + pick.shape[0]] = s[pick].sum(1) / c[pick].sum(1)
    return out


def _wmean(v: np.ndarray, w: np.ndarray | None) -> float:
    if not len(v):
        return math.nan
    return float(v.mean()) if w is None else (float((v * w).sum() / w.sum()) if w.sum() > 0 else math.nan)


def cluster_bootstrap(a: np.ndarray, a_cl: np.ndarray, b: np.ndarray | None = None, b_cl: np.ndarray | None = None, *,
                      n_boot: int = N_BOOT_DEFAULT, seed: int = 0, alpha: float = 0.05,
                      b_w: np.ndarray | None = None) -> dict[str, float]:
    """Mean of `a` (minus mean of `b` if given, else minus 0) with a percentile CI and a two-sided bootstrap p-value,
    resampling whole clusters (days) independently within each group. NaN values are dropped. Deterministic in `seed`.
    `b_w` = non-negative observation weights for `b` (weighted mean; used for stratum standardisation)."""
    a, a_cl = np.asarray(a, float), np.asarray(a_cl)
    keep = ~np.isnan(a)
    a, a_cl = a[keep], a_cl[keep]
    nan = {"n_a": len(a), "n_b": 0, "mean_a": math.nan, "mean_b": math.nan, "diff": math.nan,
           "ci_lo": math.nan, "ci_hi": math.nan, "p": math.nan}
    if not len(a):
        return nan
    rng = np.random.default_rng(seed)
    boot, mb, nb = _resampled_means(a, a_cl, n_boot, rng), 0.0, 0
    if b is not None:
        b, b_cl = np.asarray(b, float), np.asarray(b_cl)
        kb = ~np.isnan(b)
        b, b_cl = b[kb], b_cl[kb]
        bw = None if b_w is None else np.asarray(b_w, float)[kb]
        if not len(b) or (bw is not None and bw.sum() <= 0):
            return nan
        boot, mb, nb = boot - _resampled_means(b, b_cl, n_boot, rng, bw), _wmean(b, bw), len(b)
    diff = float(a.mean()) - mb
    p = min(1.0, 2 * (min((boot <= 0).sum(), (boot >= 0).sum()) + 1) / (n_boot + 1))
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {"n_a": len(a), "n_b": nb, "mean_a": float(a.mean()), "mean_b": mb if b is not None else math.nan,
            "diff": diff, "ci_lo": float(lo), "ci_hi": float(hi), "p": float(p)}


def bh_qvalues(p: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg q-values (monotone, capped at 1). NaN p-values stay NaN and do not count toward m."""
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if not len(ok):
        return q
    order = ok[np.argsort(p[ok], kind="stable")]
    m = len(order)
    adj = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    q[order] = np.minimum(adj, 1.0)
    return q


def add_bh_q(rows: list[dict], family_keys: Sequence[str] = ("experiment", "baseline")) -> list[dict]:
    """Add `q` to every row: BH over each family (rows sharing `family_keys`). Returns the same rows (mutated)."""
    fams: dict[tuple, list[int]] = {}
    for i, r in enumerate(rows):
        fams.setdefault(tuple(r.get(k) for k in family_keys), []).append(i)
    for ix in fams.values():
        for i, q in zip(ix, bh_qvalues([rows[i]["p"] for i in ix])):
            rows[i]["q"] = float(q)
    return rows


def _era_diff(t: pl.DataFrame, base: pl.DataFrame | None, metric: str, post: bool) -> float:
    """Point estimate of the effect within one era (test mean minus (weighted) base mean, or minus 0)."""
    t = t.filter(pl.col("post2013") == post)[metric].drop_nans().drop_nulls().to_numpy()
    if not len(t):
        return math.nan
    if base is None:
        return float(t.mean())
    bb = base.filter(pl.col("post2013") == post).filter(~pl.col(metric).is_nan() & pl.col(metric).is_not_null())
    if not bb.height:
        return math.nan
    w = bb["w"].to_numpy() if "w" in bb.columns else None
    return float(t.mean()) - _wmean(bb[metric].to_numpy(), w)


def compare(test: pl.DataFrame, base: pl.DataFrame | None, *, keys: Mapping[str, object], metrics: Sequence[str] = METRICS,
            n_boot: int = N_BOOT_DEFAULT, seed: int = 0, base_name: str = "placebo") -> list[dict]:
    """One tidy row per (horizon, metric): `test` vs `base` (None = vs zero). Frames are `forward_returns` output.
    If `base` has a `w` column the base mean is weighted by it. Rows carry the era split (`diff_pre`, `diff_post`,
    `same_sign`); `q` is added by the experiment via `add_bh_q` once the whole family is known."""
    rows = []
    for h in sorted(test["horizon"].unique().to_list()):
        t = test.filter(pl.col("horizon") == h)
        b = None if base is None else base.filter(pl.col("horizon") == h)
        bw = None if b is None or "w" not in b.columns else b["w"].to_numpy()
        for m in metrics:
            r = cluster_bootstrap(t[m].to_numpy(), t["day"].to_numpy(), None if b is None else b[m].to_numpy(),
                                  None if b is None else b["day"].to_numpy(), n_boot=n_boot, seed=seed, b_w=bw)
            pre, post = _era_diff(t, b, m, False), _era_diff(t, b, m, True)
            same = bool(pre * post > 0) if not (math.isnan(pre) or math.isnan(post)) else None
            rows.append({**keys, "baseline": base_name if base is not None else "zero", "horizon": h, "metric": m, **r,
                         "diff_pre": pre, "diff_post": post, "same_sign": same})
    return rows


# ---------------------------------------------------------------------------------------------------------------
# trial log

def _clean(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, (np.floating, np.integer)):
        return _clean(x.item())
    if isinstance(x, Mapping):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


RESULT_KEYS = frozenset({"n_a", "n_b", "mean_a", "mean_b", "diff", "ci_lo", "ci_hi", "p", "q", "diff_pre", "diff_post",
                         "same_sign"})


def log_comparisons(experiment: str, params: Mapping, rows: Sequence[Mapping], *, log_path: Path | None,
                    enabled: bool = True, result_keys: frozenset[str] = RESULT_KEYS) -> int:
    """Append ONE trial per compared (key, horizon, metric) row, params = full config + the row's key. Returns count.
    The DSR needs the honest number of looks, so every metric the report prints is a trial. `log_path` is REQUIRED
    when logging (ValueError otherwise): the default trial log is never written implicitly."""
    if not enabled:
        return 0
    if log_path is None:
        raise ValueError("trial logging needs an explicit log_path (use log=False, a tmp path, or scratch_log_path "
                         "for rehearsals); the default trial log is never used implicitly")
    for r in rows:
        key = {k: v for k, v in r.items() if k not in result_keys}
        trials.log_trial(experiment, _clean({**params, **key}), metrics=_clean({k: r[k] for k in result_keys if k in r}),
                         log_path=log_path)
    return len(rows)


# ---------------------------------------------------------------------------------------------------------------
# experiment 2: round numbers vs placebo grid (Osler design)

ROUND_FAMILIES = {"round_00": (100.0, 0.0), "round_50": (100.0, 50.0)}  # (spacing_pips, offset_pips)


def grid_crossings(ba: BarArrays, spacing_pips: float, offset_pips: float, *, refractory: int,
                   exclude_near_50: float | None = None, pip: float = PIP) -> tuple[np.ndarray, np.ndarray]:
    """Bars whose MID CLOSE crosses a grid line `offset + k*spacing` (pips) versus the previous close.

    Known at the bar close (zero lag). Returns (bar idx, +1 up / -1 down). A line is re-armed only `refractory` bars
    after its last accepted crossing (price chopping around a line is one event, and overlapping forward windows would
    inflate n). With `exclude_near_50`, lines within that many pips of a 00/50 line are dropped (placebo purity).
    """
    x = ba.mid_c / pip
    f = np.floor((x - offset_pips) / spacing_pips + 1e-9)
    moved = np.flatnonzero(f[1:] != f[:-1]) + 1
    last: dict[int, int] = {}
    idx, dirs = [], []
    for i in moved:
        up = x[i] > x[i - 1]
        k = int(f[i] if up else f[i - 1])  # the line actually crossed (highest if up, lowest if down)
        if exclude_near_50 is not None:
            r = (offset_pips + k * spacing_pips) % 50.0
            if min(r, 50.0 - r) <= exclude_near_50:
                continue
        if k in last and i - last[k] < refractory:
            continue
        last[k] = int(i)
        idx.append(int(i))
        dirs.append(1 if up else -1)
    return np.array(idx, dtype=np.int64), np.array(dirs, dtype=np.int64)


PLACEBO_SPACING = 100.0  # = the real families' spacing: same lines per pip, so the same visit rate per line
PLACEBO_OFFSETS = (13.0, 63.0)  # one placebo line per real line, 13 pips from any 00/50 level


def round_number_experiment(bars: pl.DataFrame, cost_fn: CostFn, *, horizons: Sequence[int] = (3, 6, 12),
                            target_pips: float = 5.0, refractory: int | None = None,
                            placebo_spacing: float = PLACEBO_SPACING, placebo_offsets: Sequence[float] = PLACEBO_OFFSETS,
                            placebo_exclude: float = 2.0, n_boot: int = N_BOOT_DEFAULT, seed: int = 0,
                            log_path: Path | None = None, log: bool = True) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Forward move after crossing 00 / 50 lines vs crossing the placebo grid. Direction = the crossing direction, so
    positive = continuation (Osler SR150). Returns (observations, comparison):
      observations: one row per (crossing, horizon) with `family`, + forward_returns columns
      comparison  : per (family, horizon, metric): real-vs-placebo diff with bootstrap CI (baseline='placebo') and
                    real-vs-zero (baseline='zero'); net_pips rows are net of cost_fn, gross_pips rows are not.
    Placebo = the real grid shifted (same spacing, same number of lines per pip, same refractory), so a placebo line is
    visited as often as a real one and the crossing-size selection is identical (the former 17-pip grid had ~6x the
    lines, a different size bias). The placebo pools one grid per offset (one per real family)."""
    ba = BarArrays.from_frame(bars)
    ref = refractory if refractory is not None else max(horizons)
    obs = []
    for fam, grids in {**{f: [v] for f, v in ROUND_FAMILIES.items()},
                       PLACEBO: [(placebo_spacing, o) for o in placebo_offsets]}.items():
        parts = [grid_crossings(ba, sp, off, refractory=ref, exclude_near_50=placebo_exclude if fam == PLACEBO else None)
                 for sp, off in grids]
        idx, d = np.concatenate([x[0] for x in parts]), np.concatenate([x[1] for x in parts])
        o = np.argsort(idx, kind="stable")
        obs.append(forward_returns(ba, idx[o], d[o], horizons, cost_fn, target_pips=target_pips).with_columns(family=pl.lit(fam)))
    obs_df = pl.concat(obs)
    plc = obs_df.filter(pl.col("family") == PLACEBO)
    rows: list[dict] = []
    for fam in ROUND_FAMILIES:
        real = obs_df.filter(pl.col("family") == fam)
        for base in (plc, None):
            rows += compare(real, base, keys={"experiment": "round_numbers", "family": fam}, n_boot=n_boot, seed=seed)
    add_bh_q(rows)
    cmp_df = pl.DataFrame(rows)
    params = {"horizons": list(horizons), "target_pips": target_pips, "refractory": ref, "placebo_spacing": placebo_spacing,
              "placebo_offsets": list(placebo_offsets), "placebo_exclude": placebo_exclude, "n_boot": n_boot, "seed": seed}
    log_comparisons("p2_6_round_numbers", params, rows, log_path=log_path, enabled=log)
    return obs_df, cmp_df


# ---------------------------------------------------------------------------------------------------------------
# experiment 4: sweep outcome base rates and forward return per class, real vs placebo levels

DEPTH_EDGES = (0.25, 0.5, 1.0)  # penetration in ATR
DEPTH_LABELS = ("<0.25", "0.25-0.5", "0.5-1", "1+")


def _json_col(df: pl.DataFrame, col: str) -> list[dict]:
    return [json.loads(x) if x else {} for x in df[col].to_list()]


def depth_bucket(pen_atr: float | None, edges: Sequence[float] = DEPTH_EDGES) -> str:
    if pen_atr is None or not math.isfinite(pen_atr):
        return "na"
    return DEPTH_LABELS[int(np.searchsorted(edges, pen_atr, side="right"))]


def sweep_table(events: pl.DataFrame, updates: pl.DataFrame) -> pl.DataFrame:
    """One row per `sweep_breach` event: level_type / group / penetration (primary_* first), breach `known_at`,
    breach `direction` (+1 = above a BSL), session and depth bucket, and the DELAYED outcome from the state updates:
    `resolved_class` ('unresolved' if none yet) and `resolved_at` (that update's known_at; a target, never a feature)."""
    sw = events.filter(pl.col(EV_TYPE) == SWEEP_TYPE)
    schema = {"event_id": pl.String, "known_at": events.schema[EV_KNOWN], "direction": pl.Int64, "level_type": pl.String,
              "group": pl.String, "penetration_atr": pl.Float64, "depth": pl.String, "is_placebo": pl.Boolean,
              "resolved_class": pl.String, "resolved_at": events.schema[EV_KNOWN], "session": pl.String}
    if sw.height == 0:
        return pl.DataFrame(schema=schema)
    resolved: dict[str, tuple] = {}
    up = updates.filter(pl.col(UP_ID).is_in(sw[EV_ID].implode())).sort(UP_KNOWN)
    for eid, ts, ch in zip(up[UP_ID], up[UP_KNOWN], _json_col(up, UP_CHANGES)):
        if ch.get(CLASS_KEY) is not None:
            resolved[eid] = (ch[CLASS_KEY], ts)
    rows = []
    for r, a in zip(sw.iter_rows(named=True), _json_col(sw, EV_ATTRS)):
        lt = first_key(a, LEVEL_TYPE_KEYS, "unknown")
        grp = first_key(a, GROUP_KEYS, PLACEBO if lt == PLACEBO else "unknown")
        srcs = a.get(SOURCE_GROUPS_KEY)
        srcs = list(srcs) if isinstance(srcs, (list, tuple)) and len(srcs) else [grp]
        # a merged breach is placebo only if ALL its sources are; one real source makes it real
        is_plc = all(g == PLACEBO for g in srcs)
        if not is_plc and grp == PLACEBO:
            grp = next(g for g in srcs if g != PLACEBO)
        elif is_plc:
            grp = PLACEBO
        pen = first_key(a, PENETRATION_KEYS)
        pen = float(pen) if pen is not None else math.nan
        cls, rat = resolved.get(r[EV_ID], ("unresolved", None))
        rows.append({"event_id": r[EV_ID], "known_at": r[EV_KNOWN], "direction": int(r[EV_DIR]), "level_type": lt, "group": grp,
                     "penetration_atr": pen, "depth": depth_bucket(pen), "is_placebo": is_plc,
                     "resolved_class": cls, "resolved_at": rat})
    out = pl.DataFrame(rows, schema={k: v for k, v in schema.items() if k != "session"})
    return out.with_columns(session_expr("known_at").alias("session"))


def sweep_base_rates(sw: pl.DataFrame, by: Sequence[str]) -> pl.DataFrame:
    """Counts and rates of the three classes per `by` cell. Rates are shares of RESOLVED sweeps in the cell
    (wick + failed + held = 1); `n_unresolved` are breaches too recent for their N-bar window (data end)."""
    agg = [pl.len().alias("n")] + [(pl.col("resolved_class") == c).sum().alias(f"n_{c}") for c in CLASSES]
    out = (sw.group_by(list(by), maintain_order=False).agg(agg)
           .with_columns(n_resolved=sum(pl.col(f"n_{c}") for c in CLASSES)))
    out = out.with_columns(n_unresolved=pl.col("n") - pl.col("n_resolved"))
    out = out.with_columns([(pl.col(f"n_{c}") / pl.col("n_resolved")).alias(f"rate_{c}") for c in CLASSES])
    return out.sort(list(by))


def implied_direction(cls: str, breach_dir: int) -> int:
    """Trade direction the class implies: a wick sweep or failed breakout reverses (-breach), a held breakout continues."""
    return breach_dir if cls == "held_breakout" else -breach_dir


def stratify_placebo(real: pl.DataFrame, plc: pl.DataFrame, *, min_plc: int = 5) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Match placebo to real WITHIN strata (sweep session x depth bucket), per horizon.
    Returns (real rows kept, placebo rows with weight `w`): the placebo stratum is reweighted so its total weight equals
    the real count in that stratum, so the weighted placebo mean is the real stratum mix applied to placebo outcomes.
    Strata with fewer than `min_plc` placebo rows, or no real rows, are dropped from both sides."""
    st = pl.col("sweep_session") + "|" + pl.col("depth")
    r, p = real.with_columns(stratum=st), plc.with_columns(stratum=st)
    nr = r.group_by("horizon", "stratum").agg(n_real=pl.len())
    npl = p.group_by("horizon", "stratum").agg(n_plc=pl.len())
    tab = nr.join(npl, on=["horizon", "stratum"], how="inner").filter(pl.col("n_plc") >= min_plc)
    tab = tab.with_columns(w=pl.col("n_real") / pl.col("n_plc"))
    return (r.join(tab.select("horizon", "stratum"), on=["horizon", "stratum"], how="inner"),
            p.join(tab.select("horizon", "stratum", "w"), on=["horizon", "stratum"], how="inner"))


def sweep_experiment(bars: pl.DataFrame, events: pl.DataFrame, updates: pl.DataFrame, cost_fn: CostFn, *,
                     horizons: Sequence[int] = (3, 6, 12), min_n: int = 30, metrics: Sequence[str] = PRIMARY_METRICS,
                     n_boot: int = N_BOOT_DEFAULT, seed: int = 0, log_path: Path | None = None,
                     log: bool = True, require_placebo: bool = True) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Returns (rates, observations, comparison).
      rates       : base rates by group, level_type, session, depth, and group x depth (see `sweep_base_rates`)
      observations: forward returns after each RESOLVED sweep, entered at the close of its resolution bar in the
                    class-implied direction (positive = the ICT story: reversal for wick/failed, continuation for held)
      comparison  : per (class, group, horizon, metric) real-vs-placebo (baseline='placebo') and vs zero; group
                    'real_all' pools every non-placebo group. Cells with fewer than `min_n` sweeps are skipped."""
    sw = sweep_table(events, updates)
    rates = pl.concat([sweep_base_rates(sw, [d]).with_columns(dim=pl.lit(d), key=pl.col(d).cast(pl.String)).drop(d)
                       for d in ("group", "level_type", "session", "depth")]
                      + [sweep_base_rates(sw, ["group", "depth"]).with_columns(
                          dim=pl.lit("group|depth"), key=pl.col("group") + "|" + pl.col("depth")).drop("group", "depth")],
                      how="vertical_relaxed")
    ba = BarArrays.from_frame(bars)
    pos = pl.DataFrame({"resolved_at": bars.sort(B_TS)[B_TS], "idx": np.arange(bars.height)})
    res = sw.filter(pl.col("resolved_class") != "unresolved").join(pos, on="resolved_at", how="inner", maintain_order="left")
    if res.height:
        res = res.with_columns(pl.when(pl.col("resolved_class") == "held_breakout").then(pl.col("direction"))
                               .otherwise(-pl.col("direction")).alias("implied"))  # = implied_direction()
        fr = forward_returns(ba, res["idx"].to_numpy(), res["implied"].to_numpy(), horizons, cost_fn)
        meta = res.select(pl.int_range(pl.len()).alias("sig"), "event_id", "resolved_class", "group", "level_type",
                          "depth", "is_placebo", pl.col("session").alias("sweep_session"))
        obs = fr.join(meta, on="sig", how="inner")
    else:
        obs = pl.DataFrame()
    rows: list[dict] = []
    if obs.height:
        if require_placebo and not obs["is_placebo"].any():
            raise ValueError("sweep comparison has zero placebo observations: build the sweep detector with placebo "
                             "groups included (see sweep_detector_groups), or pass require_placebo=False")
        for cls in CLASSES:
            c = obs.filter(pl.col("resolved_class") == cls)
            plc = c.filter(pl.col("is_placebo"))
            real = c.filter(~pl.col("is_placebo"))
            cells = [("real_all", real)] + [(g, real.filter(pl.col("group") == g)) for g in sorted(real["group"].unique())]
            for name, cell in cells:
                if cell.filter(pl.col("horizon") == horizons[0]).height < min_n:
                    continue
                keys = {"experiment": "sweep_outcomes", "class": cls, "group": name}
                if plc.filter(pl.col("horizon") == horizons[0]).height >= min_n:
                    sc, sp = stratify_placebo(cell, plc)
                    if sc.height:
                        rows += compare(sc, sp, keys={**keys, "stratified": "session x depth"}, metrics=metrics,
                                        n_boot=n_boot, seed=seed)
                rows += compare(cell, None, keys=keys, metrics=metrics, n_boot=n_boot, seed=seed)
    add_bh_q(rows)
    params = {"horizons": list(horizons), "min_n": min_n, "metrics": list(metrics), "n_boot": n_boot, "seed": seed,
              "depth_edges": list(DEPTH_EDGES)}
    log_comparisons("p2_6_sweep_outcomes", params, rows, log_path=log_path, enabled=log)
    return rates, obs, pl.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# experiment 6: displacement continuation vs matched non-displacement bars

def match_controls(ba: BarArrays, disp_idx: np.ndarray, disp_dir: np.ndarray, *, n_controls: int = 3, n_atr_buckets: int = 3,
                   seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Matched controls for displacement bars: random non-displacement bars with the SAME session, ATR[t-1] regime
    (quantile bucket of all usable bars) and body direction, drawn with replacement from that stratum.

    Returns (control bar idx, owner position in `disp_idx`). Displacements whose stratum holds no candidate get no
    controls. The ATR quantile edges use the whole sample: a stratification for matching only, never a signal input."""
    body = ba.mid_c - ba.mid_o
    usable = np.isfinite(ba.atr_prev) & (ba.atr_prev > 0)
    edges = np.quantile(ba.atr_prev[usable], np.linspace(0, 1, n_atr_buckets + 1)[1:-1]) if usable.any() else np.array([])
    bucket = np.searchsorted(edges, ba.atr_prev, side="right")
    is_disp = np.zeros(len(ba), bool)
    is_disp[disp_idx] = True
    strata: dict[tuple, list[int]] = {}
    for i in np.flatnonzero(usable & ~is_disp & (body != 0)):
        strata.setdefault((ba.session[i], int(bucket[i]), int(np.sign(body[i]))), []).append(int(i))
    rng = np.random.default_rng(seed)
    out_idx, owner = [], []
    for pos, (i, d) in enumerate(zip(disp_idx, disp_dir)):
        if not usable[i]:
            continue
        pool = strata.get((ba.session[i], int(bucket[i]), int(d)))
        if pool:
            out_idx += rng.choice(pool, size=n_controls, replace=True).tolist()
            owner += [pos] * n_controls
    return np.array(out_idx, dtype=np.int64), np.array(owner, dtype=np.int64)


def displacement_experiment(bars: pl.DataFrame, events: pl.DataFrame, cost_fn: CostFn, *,
                            horizons: Sequence[int] = (1, 3, 6, 12), n_controls: int = 3, n_atr_buckets: int = 3,
                            min_n: int = 30, metrics: Sequence[str] = PRIMARY_METRICS, n_boot: int = N_BOOT_DEFAULT, seed: int = 0,
                            log_path: Path | None = None, log: bool = True) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Forward move after a displacement bar (entry at its close, in its direction: positive = continuation) vs matched
    non-displacement bars (same session, ATR regime and body direction, entered the same way).
    Returns (observations with `kind` in {displacement, control}, comparison, match summary dict). Comparisons are
    all sessions pooled plus each session with >= min_n displacements: displacement vs control (baseline
    'matched_control') and displacement vs zero (net of cost_fn)."""
    ba = BarArrays.from_frame(bars)
    ev = events.filter(pl.col(EV_TYPE) == DISP_TYPE).select(EV_KNOWN, EV_DIR)
    pos = pl.DataFrame({EV_KNOWN: bars.sort(B_TS)[B_TS], "idx": np.arange(bars.height)})
    ev = ev.join(pos, on=EV_KNOWN, how="inner", maintain_order="left").filter(pl.col(EV_DIR) != 0)
    d_idx, d_dir = ev["idx"].to_numpy(), ev[EV_DIR].to_numpy().astype(np.int64)
    c_idx, owner = match_controls(ba, d_idx, d_dir, n_controls=n_controls, n_atr_buckets=n_atr_buckets, seed=seed)
    kw = dict(target_pips=5.0)
    dfr = forward_returns(ba, d_idx, d_dir, horizons, cost_fn, **kw).with_columns(kind=pl.lit("displacement"))
    cfr = forward_returns(ba, c_idx, d_dir[owner] if len(owner) else owner, horizons, cost_fn, **kw).with_columns(kind=pl.lit("control"))
    obs = pl.concat([dfr, cfr])
    summary = {"n_displacement": len(d_idx), "n_matched": int(len(np.unique(owner))), "n_unmatched": len(d_idx) - int(len(np.unique(owner))),
               "n_controls": len(c_idx)}
    rows: list[dict] = []
    for name in ["all", *sorted(dfr["session"].unique().to_list())]:
        t = dfr if name == "all" else dfr.filter(pl.col("session") == name)
        c = cfr if name == "all" else cfr.filter(pl.col("session") == name)
        if t.filter(pl.col("horizon") == horizons[0]).height < min_n:
            continue
        keys = {"experiment": "displacement", "session": name}
        rows += compare(t, c, keys=keys, metrics=metrics, n_boot=n_boot, seed=seed, base_name="matched_control")
        rows += compare(t, None, keys=keys, metrics=metrics, n_boot=n_boot, seed=seed)
    add_bh_q(rows)
    params = {"horizons": list(horizons), "n_controls": n_controls, "n_atr_buckets": n_atr_buckets, "min_n": min_n,
              "metrics": list(metrics), "n_boot": n_boot, "seed": seed}
    log_comparisons("p2_6_displacement", params, rows, log_path=log_path, enabled=log)
    return obs, pl.DataFrame(rows), summary


# ---------------------------------------------------------------------------------------------------------------
# runner, markdown report, real-run entry point

def sweep_detector_groups() -> frozenset[str]:
    """The sweep detector's default groups PLUS placebo (it excludes placebo by default; this experiment needs it)."""
    from tcn_alpha.smc.sweep import DEFAULT_GROUPS
    return frozenset(DEFAULT_GROUPS) | {PLACEBO}


def run_detectors(bars: pl.DataFrame, tf: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(events, state_updates) of the displacement and sweep detectors, sweep built with placebo groups included."""
    from tcn_alpha.smc.core import run_detector
    from tcn_alpha.smc.displacement import Displacement
    from tcn_alpha.smc.sweep import SweepDetector
    d = run_detector(Displacement(tf), bars)
    w = run_detector(SweepDetector(tf, groups=sweep_detector_groups()), bars)
    return pl.concat([d.events, w.events]), pl.concat([d.state_updates, w.state_updates])


def run_all(bars: pl.DataFrame, events: pl.DataFrame, updates: pl.DataFrame, cost_fn: CostFn, *,
            horizons: Sequence[int] = (3, 6, 12), n_boot: int = N_BOOT_DEFAULT, seed: int = 0, log_path: Path | None = None,
            log: bool = True) -> dict[str, pl.DataFrame]:
    """All three experiments on the SAME arguments: `bars` (bars schema), `events`/`updates` (core event frames from
    the sweep and displacement detectors; use `run_detectors`, since the suite sweep excludes placebo), and a cost callable. Every compared
    configuration is appended to the trial log. Returns the report tables."""
    kw = {"n_boot": n_boot, "seed": seed, "log_path": log_path, "log": log}
    _, round_cmp = round_number_experiment(bars, cost_fn, horizons=horizons, **kw)
    rates, _, sweep_cmp = sweep_experiment(bars, events, updates, cost_fn, horizons=horizons, **kw)
    _, disp_cmp, disp_match = displacement_experiment(bars, events, cost_fn, horizons=horizons, **kw)
    return {"round_numbers": round_cmp, "sweep_rates": rates, "sweep_outcomes": sweep_cmp, "displacement": disp_cmp,
            "displacement_match": pl.DataFrame([disp_match])}


def to_markdown(df: pl.DataFrame, digits: int = 3) -> str:
    """Pipe table; floats rounded, NaN/None blank."""
    def cell(v) -> str:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return ""
        return f"{v:.{digits}f}" if isinstance(v, float) else str(v)
    if df.width == 0:
        return "(empty)"
    head = "| " + " | ".join(df.columns) + " |\n| " + " | ".join("---" for _ in df.columns) + " |"
    return "\n".join([head] + ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.iter_rows()])


_PREAMBLE = {
    "round_numbers": "Spec §10 experiment 2. Positive = continuation in the crossing direction. `family` round_00 / round_50 vs the "
                     "17-pip placebo grid (offset 5, lines within 2 pips of a 00/50 line dropped). baseline=placebo rows are the "
                     "real-minus-placebo difference with a day-cluster bootstrap 95% CI; baseline=zero rows test the mean itself. "
                     "net_pips = gross_pips - cost model round trip; exec_pips uses actual bid/ask (do not subtract the model cost from it).",
    "sweep_outcomes": "Spec §10 experiment 4. Entry at the close of the class-resolution bar, in the class-implied direction "
                      "(reversal for wick_sweep / failed_breakout, continuation for held_breakout). group real_all = every non-placebo "
                      "group. Cells under min_n are skipped.",
    "displacement": "Spec §10 experiment 6. Positive = continuation of the displacement bar's direction; controls match session, "
                    "ATR[t-1] quantile bucket and body direction.",
}


def write_report(path: Path, title: str, tables: Mapping[str, pl.DataFrame], preamble: str = "") -> Path:
    """One markdown file: title, preamble, one section per table."""
    parts = [f"# {title}", "", preamble, ""]
    for name, df in tables.items():
        parts += [f"## {name}", "", to_markdown(df), ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts))
    return path


def write_reports(results: Mapping[str, pl.DataFrame], out_dir: Path) -> list[Path]:
    """round_numbers.md, sweep_outcomes.md (rates + outcomes), displacement.md (+ match summary), and a CSV per table."""
    groups = {"round_numbers": ["round_numbers"], "sweep_outcomes": ["sweep_rates", "sweep_outcomes"],
              "displacement": ["displacement_match", "displacement"]}
    out = [write_report(out_dir / f"{g}.md", f"P2.6 {g}", {k: results[k] for k in ks}, _PREAMBLE[g]) for g, ks in groups.items()]
    for k, df in results.items():
        df.write_csv(out_dir / f"{k}.csv")
        out.append(out_dir / f"{k}.csv")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """REAL-DATA entry point. Do not run before Gate 1 passes (detector contracts still moving). Loads development-year
    bars only (splits guard), runs the sweep and displacement detectors, costs from the stored dev-years spread profile.

      python -m tcn_alpha.research.detector_experiments --i-confirm-gate1-passed --instrument EUR_USD --tf M5 \\
          --start 2018-01-01 --end 2019-01-01 --out reports/experiments
    """
    import argparse
    p = argparse.ArgumentParser(prog="python -m tcn_alpha.research.detector_experiments")
    p.add_argument("--i-confirm-gate1-passed", action="store_true", required=True)
    p.add_argument("--instrument", default="EUR_USD")
    p.add_argument("--tf", required=True)
    p.add_argument("--start", required=True, help="UTC, inclusive (development years only)")
    p.add_argument("--end", required=True, help="UTC, exclusive")
    p.add_argument("--out", type=Path, default=Path("reports/experiments"))
    p.add_argument("--horizons", type=int, nargs="+", default=[3, 6, 12])
    p.add_argument("--n-boot", type=int, default=N_BOOT_DEFAULT)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--trial-log", type=Path, help="explicit trial log path (the real, counted log)")
    g.add_argument("--scratch", action="store_true", help="rehearsal: log to <out>/scratch/trials_scratch.jsonl")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    # lazy: nothing above this line can touch the data stores
    from tcn_alpha import config
    from tcn_alpha.backtest.costs import CostModel
    from tcn_alpha.data import splits
    from tcn_alpha.viz.events import to_utc
    t0, t1 = to_utc(a.start), to_utc(a.end)
    if t0 < splits.SPLIT.dev_start or t1 > splits.SPLIT.dev_end:
        raise SystemExit("window must lie inside the development split")
    bars = splits.load_bars(a.instrument, a.tf, t0, t1, purpose="development")
    if bars.height == 0:
        raise SystemExit("no bars for the requested window")
    events, updates = run_detectors(bars, a.tf)
    cost = model_cost(CostModel.from_data_root(config.data_dir(), a.instrument))
    log_path = scratch_log_path(a.out) if a.scratch else a.trial_log
    res = run_all(bars, events, updates, cost, horizons=tuple(a.horizons), n_boot=a.n_boot, seed=a.seed, log_path=log_path)
    for path in write_reports(res, a.out):
        print(path)
    from tcn_alpha.data import news
    from tcn_alpha.research import time_vol
    tv = time_vol.time_vol_experiment(bars, news.load_events(), cost, n_boot=a.n_boot, seed=a.seed, log_path=log_path)
    (a.out / "time_vol.md").write_text(time_vol.render_markdown(tv))
    print(a.out / "time_vol.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
