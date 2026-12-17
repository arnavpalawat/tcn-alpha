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
Every compared configuration is appended to the trial log (`validation.trials.log_trial`).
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
CostFn = Callable[[dt.datetime], float]  # entry timestamp -> expected round-trip cost in pips
METRICS = ("gross_pips", "exec_pips", "net_pips", "gross_atr", "mfe_pips", "hit_target")

# ---------------------------------------------------------------------------------------------------------------
# Every column-name / attrs-key assumption about the detector tables lives here (contracts are still moving).
# Merged-breach fields are read as `primary_*` first, falling back to the legacy name.
EV_ID, EV_TYPE, EV_KNOWN, EV_DIR, EV_ATTRS = "event_id", "type", "known_at", "direction", "attrs"
UP_ID, UP_KNOWN, UP_CHANGES = "event_id", "known_at", "changes"
SWEEP_TYPE, DISP_TYPE = "sweep_breach", "displacement"
LEVEL_TYPE_KEYS = ("primary_level_type", "level_type")
GROUP_KEYS = ("primary_group", "group")
PENETRATION_KEYS = ("primary_penetration_atr", "penetration_atr")
CLASS_KEY = "resolved_class"
CLASSES = ("wick_sweep", "failed_breakout", "held_breakout")
PLACEBO = "placebo"
B_TS, B_MID_H, B_MID_L, B_MID_C, B_BID_C, B_ASK_C, B_MID_O = (
    "ts_close", "mid_h", "mid_l", "mid_c", "bid_c", "ask_c", "mid_o")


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
    atr_prev, + METRICS + bars_to_target.
    """
    ix, d = np.asarray(idx, dtype=np.int64), np.asarray(direction, dtype=np.int64)
    if len(ix) != len(d) or (len(d) and not np.isin(d, (-1, 1)).all()):
        raise ValueError("idx/direction must match and direction must be +1/-1")
    n, frames = len(ba), []
    cost = np.array([cost_fn(ba.ts[i]) for i in ix], dtype=float)
    ts_ns = np.array([t.timestamp() for t in ba.ts])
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
            "session": ba.session[i], "atr_prev": atr, "gross_pips": gross, "exec_pips": ex,
            "net_pips": gross - cost[sel], "gross_atr": np.where(atr > 0, gross * pip / atr, np.nan),
            "mfe_pips": exc.max(axis=1), "hit_target": hit_any.astype(float), "bars_to_target": btt}))
    schema = {"sig": pl.Int64, "idx": pl.Int64, "horizon": pl.Int64, "direction": pl.Int64, "day": pl.Int64,
              "session": pl.String, "atr_prev": pl.Float64, **{m: pl.Float64 for m in METRICS}, "bars_to_target": pl.Float64}
    return pl.concat(frames) if frames else pl.DataFrame(schema=schema)


# ---------------------------------------------------------------------------------------------------------------
# cluster bootstrap

def _cluster_stats(vals: np.ndarray, cl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, inv = np.unique(cl, return_inverse=True)
    return np.bincount(inv, weights=vals), np.bincount(inv).astype(float)


def _resampled_means(vals: np.ndarray, cl: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    s, c = _cluster_stats(vals, cl)
    k, out = len(s), np.empty(n_boot)
    for a in range(0, n_boot, 500):
        pick = rng.integers(0, k, size=(min(500, n_boot - a), k))
        out[a:a + pick.shape[0]] = s[pick].sum(1) / c[pick].sum(1)
    return out


def cluster_bootstrap(a: np.ndarray, a_cl: np.ndarray, b: np.ndarray | None = None, b_cl: np.ndarray | None = None, *,
                      n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict[str, float]:
    """Mean of `a` (minus mean of `b` if given, else minus 0) with a percentile CI and a two-sided bootstrap p-value,
    resampling whole clusters (days) independently within each group. NaN values are dropped. Deterministic in `seed`."""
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
        if not len(b):
            return nan
        boot, mb, nb = boot - _resampled_means(b, b_cl, n_boot, rng), float(b.mean()), len(b)
    diff = float(a.mean()) - mb
    p = min(1.0, 2 * (min((boot <= 0).sum(), (boot >= 0).sum()) + 1) / (n_boot + 1))
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {"n_a": len(a), "n_b": nb, "mean_a": float(a.mean()), "mean_b": mb if b is not None else math.nan,
            "diff": diff, "ci_lo": float(lo), "ci_hi": float(hi), "p": float(p)}


def compare(test: pl.DataFrame, base: pl.DataFrame | None, *, keys: Mapping[str, object], metrics: Sequence[str] = METRICS,
            n_boot: int = 2000, seed: int = 0) -> list[dict]:
    """One tidy row per (horizon, metric): `test` vs `base` (None = vs zero). Frames are `forward_returns` output."""
    rows = []
    for h in sorted(test["horizon"].unique().to_list()):
        t = test.filter(pl.col("horizon") == h)
        b = None if base is None else base.filter(pl.col("horizon") == h)
        for m in metrics:
            r = cluster_bootstrap(t[m].to_numpy(), t["day"].to_numpy(), None if b is None else b[m].to_numpy(),
                                  None if b is None else b["day"].to_numpy(), n_boot=n_boot, seed=seed)
            rows.append({**keys, "baseline": "placebo" if base is not None else "zero", "horizon": h, "metric": m, **r})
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


def log_comparisons(experiment: str, params: Mapping, rows: Sequence[Mapping], *, log_path: Path | None,
                    enabled: bool = True) -> int:
    """Append ONE trial per compared (key, horizon, metric) row, params = full config + the row's key. Returns count.
    The DSR needs the honest number of looks, so every metric the report prints is a trial."""
    if not enabled:
        return 0
    res_keys = {"n_a", "n_b", "mean_a", "mean_b", "diff", "ci_lo", "ci_hi", "p"}
    for r in rows:
        key = {k: v for k, v in r.items() if k not in res_keys}
        trials.log_trial(experiment, _clean({**params, **key}), metrics=_clean({k: r[k] for k in res_keys if k in r}),
                         log_path=log_path)
    return len(rows)
