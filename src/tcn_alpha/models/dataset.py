"""P4.1 Dataset builder: labelled candidates + bars + detector-suite features -> `contract.Dataset`.

Every input at a candidate is read through the premise harness's `asof_index` (last bar with ts_close <= known_at),
so nothing after known_at can enter a row. Concepts and context are the premise harness's own definitions
(`default_concept_cols`, `context_matrix`); candidate cleaning is `premise._clean_candidates` (censored, null-label and
entry_beyond_barrier rows dropped). Windows are the `window` bars ENDING at the asof bar (inclusive), scale-free.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence

import numpy as np
import polars as pl

from tcn_alpha.data import splits
from tcn_alpha.models.contract import META_SCHEMA, UTC_US, Dataset
from tcn_alpha.research import premise as pm
from tcn_alpha.validation import cv

WINDOW_FEATURES = ("ret_atr", "range_atr", "body_atr", "upper_wick", "lower_wick", "spread_atr", "mask")
ATR_N = 14


def bar_features(bars: pl.DataFrame, *, atr_n: int = ATR_N) -> np.ndarray:
    """(n_bars, len(WINDOW_FEATURES)) scale-free per-bar features; row i uses only bars <= i (causal ATR from
    premise._atr, which includes the bar itself). Non-finite values (ATR warm-up, zero range) -> 0 with mask 0."""
    ts = bars[pm.TS].cast(pm._US).dt.epoch("us").to_numpy()
    if ts.size > 1 and bool((np.diff(ts) <= 0).any()):
        raise ValueError("bars must be strictly increasing in ts_close")
    o, h, l, c = (bars[f"mid_{x}"].to_numpy().astype(float) for x in "ohlc")
    spr = bars["spread_c"].to_numpy().astype(float)
    atr = pm._atr(bars, atr_n)
    prev = np.r_[c[:1], c[:-1]]
    rng = h - l
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.column_stack([
            (c - prev) / atr,
            rng / atr,
            (c - o) / atr,
            (h - np.maximum(o, c)) / rng,
            (np.minimum(o, c) - l) / rng,
            spr / atr,
        ])
    ok = np.isfinite(f).all(axis=1)
    f[~ok] = 0.0
    return np.column_stack([f, ok.astype(float)])


def gather_windows(bf: np.ndarray, idx: np.ndarray, window: int) -> np.ndarray:
    """(n, window, F) float32: rows idx-window+1..idx of `bf`, oldest first. Positions before the first bar (or all
    positions when idx < 0) are zero-padded, which includes mask == 0."""
    steps = idx[:, None] + np.arange(-window + 1, 1)[None, :]
    valid = (steps >= 0) & (idx[:, None] >= 0)
    out = bf[np.clip(steps, 0, None)].copy()
    out[~valid] = 0.0
    return out.astype(np.float32)


def build_dataset(labeled: pl.DataFrame, bars: pl.DataFrame, features: pl.DataFrame, *, window: int = 64,
                  concept_cols: Sequence[str] | None = None, purpose: str = "development") -> Dataset:
    if window < 1:
        raise ValueError("window must be >= 1")
    ev = pm._clean_candidates(labeled)
    splits.guard(ev, purpose, time_cols=("known_at", "t0", "t1"))
    cols = list(concept_cols or pm.default_concept_cols(features))
    fts, fmat = pm.feature_matrix(features, cols)
    known = ev["known_at"].cast(UTC_US)
    concepts = pm.gather(fmat, pm.asof_index(known, fts)).astype(np.float32)
    context = pm.context_matrix(bars, known).astype(np.float32)
    bts = bars[pm.TS].cast(UTC_US).dt.epoch("us").to_numpy()
    windows = gather_windows(bar_features(bars), pm.asof_index(known, bts), window)
    t0, t1 = ev["t0"].to_list(), ev["t1"].to_list()
    grid = sorted(set(t0) | set(t1))  # same grid as the premise harness
    weight = cv.average_uniqueness(t0, t1, grid) if ev.height else []
    meta = ev.select(
        pl.col("candidate_id").cast(pl.String), known.alias("known_at"),
        pl.col("t0").cast(UTC_US), pl.col("t1").cast(UTC_US), pl.col("tf").cast(pl.String),
        pl.col("direction").cast(pl.Int8), pl.col("label").cast(pl.Int8), pl.col("ret_R").cast(pl.Float64),
        pl.Series("weight", weight, dtype=pl.Float64),
    ).select(list(META_SCHEMA))
    return Dataset(meta, concepts, context, windows, tuple(cols), pm.CONTEXT_COLS, WINDOW_FEATURES)


def folds(ds: Dataset, *, test_span: dt.timedelta = dt.timedelta(days=365), embargo: dt.timedelta = dt.timedelta(days=1),
          min_train: int = 100, **kw) -> list[cv.Fold]:
    """Purged (on [t0, t1]) expanding walk-forward folds over ds.meta; row positions index the Dataset. Default 1-year
    test spans from the first full year after the first candidate; kwargs pass to cv.walk_forward_folds."""
    return list(cv.walk_forward_folds(ds.meta.select("t0", "t1"), test_span=test_span, embargo=embargo,
                                      min_train=min_train, **kw))
