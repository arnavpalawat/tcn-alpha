"""P2.7 premise test: do causal SMC concept features beat PLACEBO features at predicting triple-barrier
outcomes? (docs/smc-spec.md §10 experiments 1 and 5; research/smc/06 §5.) Decides the concept-bottleneck
premise at Gate 2: if concepts carry no more signal than placebo, the bottleneck starves.

Pure harness: every function takes its data as arguments. Nothing here loads market data; only
`main()` (the real-run entry point, see the bottom) touches the guarded loaders, and it is not run by tests.

Feature matrix (causal)
- Concept features are the suite's per-bar features keyed on `ts_close`. A candidate reads the LAST bar with
  `ts_close <= known_at` (asof backward), never a later row (`asof_index`).
- Context features (session, ATR percentile, spread) are separate, visible columns (spec §8) so the head
  does not need to route them through concept activations.

Placebo (the null) — `placebo_table`
- Default `circular_shift`: the whole concept table is rolled by ONE random offset (>= 10% of the series,
  a multiple of `period` bars so time-of-day alignment is approximately kept). Every column keeps its exact
  marginal distribution, its full autocorrelation (except one seam row) and the cross-column correlation
  between concepts (they move together); only the alignment with price and labels is destroyed.
  Context columns are NOT shifted, so the placebo head still sees real context. That is the right null for
  "do concepts add information beyond what an equally structured, misaligned feature set would?".
- Alternative `block_shuffle`: whole blocks of rows permuted jointly (marginals exact, autocorrelation kept
  inside blocks, destroyed across block edges).
- K independent placebo draws give a permutation-style rank p-value and a mean placebo metric per fold.
- Caveat: concept<->context dependence is broken in the placebo (it is a misaligned concept set, not a
  concept set that stayed consistent with context). Slow trends in a concept can be shared by shifted copies;
  shifts >= 10% of the series and block shuffles limit that, and a trending-concept artefact would favour
  the placebo (conservative for the premise).
"""

from __future__ import annotations

from collections.abc import Sequence
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

TS = "ts_close"
NY = ZoneInfo("America/New_York")
CONTEXT_COLS = ("ctx_asia", "ctx_london", "ctx_ny", "ctx_atr_pct", "ctx_spread_pips")  # "off" session = baseline
_EXCLUDE_PREFIX = ("sess_", "reg_placebo_")  # sessions are CONTEXT; reg_placebo_* are already placebo levels
_EXCLUDE_SUFFIX = ("_running_high", "_running_low", "_last_high", "_last_low")  # raw price levels, not scale-free
_EXCLUDE = {TS, "spread_flag"}
_US = pl.Datetime("us", "UTC")


def default_concept_cols(features: pl.DataFrame) -> list[str]:
    """Numeric/boolean per-bar suite features that are concepts (scale-free), in frame order."""
    out = []
    for c, t in features.schema.items():
        if c in _EXCLUDE or c.startswith(_EXCLUDE_PREFIX) or c.endswith(_EXCLUDE_SUFFIX):
            continue
        if t.is_numeric() or t == pl.Boolean:
            out.append(c)
    return out


def feature_matrix(features: pl.DataFrame, cols: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """(ts_close as int64 microseconds, n_bars x k float matrix; null/inf -> NaN). Rows must be sorted."""
    ts = features[TS].cast(_US).dt.epoch("us").to_numpy()
    if ts.size > 1 and bool((np.diff(ts) <= 0).any()):
        raise ValueError("features must be strictly increasing in ts_close")
    mat = features.select(pl.col(c).cast(pl.Float64) for c in cols).to_numpy().astype(float, copy=True)
    mat[~np.isfinite(mat)] = np.nan
    return ts, mat


def asof_index(known_at: pl.Series, bar_ts_us: np.ndarray) -> np.ndarray:
    """Row of the last bar with ts_close <= known_at (-1 if none). The ONLY join the harness uses."""
    k = known_at.cast(_US).dt.epoch("us").to_numpy()
    return np.searchsorted(bar_ts_us, k, side="right") - 1


def gather(mat: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Rows of `mat` at `idx`; idx == -1 (no bar yet) gives NaN."""
    out = mat[np.maximum(idx, 0)].copy()
    out[idx < 0] = np.nan
    return out


def _atr(bars: pl.DataFrame, n: int) -> np.ndarray:
    h, l, c = (bars[f"mid_{x}"].to_numpy().astype(float) for x in "hlc")
    prev = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    cs = np.cumsum(np.r_[0.0, tr])
    atr = np.full(len(tr), np.nan)
    if len(tr) >= n:
        atr[n - 1:] = (cs[n:] - cs[:-n]) / n  # trailing mean INCLUDING the bar itself
    return atr


def context_matrix(bars: pl.DataFrame, known_at: pl.Series, *, atr_n: int = 14, pct_window: int = 2000,
                   pip: float = 1e-4) -> np.ndarray:
    """Explicit context at each candidate's known_at (asof bar): session one-hot (NY clock: asia 20-02,
    london 02-08, ny 08-17, else baseline), causal ATR percentile over the trailing `pct_window` bars, spread
    in pips (`spread_c` of that bar). Columns = CONTEXT_COLS."""
    ts = bars[TS].cast(_US).dt.epoch("us").to_numpy()
    idx = asof_index(known_at, ts)
    atr = _atr(bars, atr_n)
    spr = bars["spread_c"].to_numpy().astype(float) / pip
    hour = known_at.cast(_US).dt.convert_time_zone("America/New_York").dt.hour().to_numpy()
    out = np.full((len(idx), len(CONTEXT_COLS)), np.nan)
    out[:, 0] = (hour >= 20) | (hour < 2)
    out[:, 1] = (hour >= 2) & (hour < 8)
    out[:, 2] = (hour >= 8) & (hour < 17)
    for r, i in enumerate(idx):
        if i < 0:
            continue
        w = atr[max(0, i - pct_window + 1): i + 1]
        w = w[np.isfinite(w)]
        if w.size and np.isfinite(atr[i]):
            out[r, 3] = float((w <= atr[i]).mean())
        out[r, 4] = spr[i]
    out[idx < 0, :3] = np.nan
    return out


def placebo_table(mat: np.ndarray, rng: np.random.Generator, *, method: str = "circular_shift", period: int = 1,
                  block: int | None = None, min_shift_frac: float = 0.1) -> np.ndarray:
    """A placebo copy of the per-bar concept table (same shape; see module docstring for why it is fair).

    circular_shift: all columns rolled by one offset in [lo, n - lo], lo >= min_shift_frac * n, a multiple of
    `period` (use bars-per-day to keep time-of-day alignment approximately).
    block_shuffle: full blocks of `block` rows (default 5*period) permuted jointly; the tail stays in place.
    """
    n = mat.shape[0]
    if method == "circular_shift":
        lo = max(period, int(np.ceil(min_shift_frac * n / period)) * period)
        hi = (n - lo) // period
        if lo // period > hi:
            raise ValueError("series too short for the requested shift")
        return np.roll(mat, int(rng.integers(lo // period, hi + 1)) * period, axis=0)
    if method == "block_shuffle":
        b = block or 5 * period
        nb = n // b
        if nb < 3:
            raise ValueError("series too short for block_shuffle")
        perm = rng.permutation(nb)
        if (perm == np.arange(nb)).all():
            perm = np.roll(perm, 1)
        out = mat.copy()
        for dst, src in enumerate(perm):
            out[dst * b:(dst + 1) * b] = mat[src * b:(src + 1) * b]
        return out
    raise ValueError(f"unknown placebo method {method!r}")


def bars_per_day(features: pl.DataFrame) -> int:
    """Median number of bars per UTC day (the natural `period` for placebo_table)."""
    days = features[TS].cast(_US).dt.truncate("1d")
    return max(1, int(features.group_by(days.alias("d")).len()["len"].median()))
