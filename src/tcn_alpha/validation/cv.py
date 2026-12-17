"""Purged + embargoed walk-forward CV and sample-uniqueness weights (roadmap P3.2).

Events are labelled intervals [t0, t1]: t0 is when the label's information starts (entry bar
`ts_close`), t1 is the label horizon end (barrier touch / timeout). Both closed, UTC.

Definitions (checked against secondary sources; the book text itself was not available online)
- Purging: López de Prado, *Advances in Financial Machine Learning* (2018), ch. 7.4 "Purging the
  Training Set": drop training observations whose label interval overlaps the test window,
  because their labels were formed from information inside the test period.
- Embargo: same chapter, 7.4.2: additionally drop training observations that START within a
  buffer right after the test window (serial correlation leaks test information forward).
  Overview: https://en.wikipedia.org/wiki/Purged_cross-validation (page may be renamed),
  https://www.interactivebrokers.com/campus/ibkr-quant-news/cross-validation-in-finance-purging-embargoing-combination/
- Average uniqueness: AFML ch. 4.3-4.4. concurrency c_t = number of labels whose span covers
  bar t; uniqueness u_{t,i} = 1/c_t for t in label i; average uniqueness of label i is the mean
  of u_{t,i} over its span. Cf. https://fynance.readthedocs.io/en/master/generated/fynance.features.labels.uniqueness_weights.html
  and https://www.mql5.com/en/articles/19850 . AFML rescales weights to sum to the label count;
  that is available via `normalize=True`.

Design notes
- Default is pure walk-forward: train = events entirely before the test window
  (t1 < test_start, i.e. purged), expanding or rolling (`train_span`). In this mode the
  embargo cannot affect the train set (nothing after the test is used); it only matters with
  `include_future=True` (purged-k-fold-style, train on both sides), where events with
  t0 in [test_end, test_end + embargo) are dropped and anything overlapping the test window
  is purged.
- Test windows are calendar windows [s, s + test_span), so weekend/holiday gaps yield empty
  windows; those are skipped (as are folds with fewer than `min_train` train events).
- Sealed data: the whole event frame, including each t1, passes through `splits.guard`
  before any fold is produced.
"""

from __future__ import annotations

import datetime as dt
from bisect import bisect_left, bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from tcn_alpha.data import splits

ZERO = dt.timedelta(0)
_EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)


def _ns(t: dt.datetime) -> int:
    """UTC epoch nanoseconds of an aware datetime (exact: datetimes have microsecond resolution)."""
    return ((t - _EPOCH) // dt.timedelta(microseconds=1)) * 1000


@dataclass(frozen=True)
class Fold:
    index: int
    train: list[int]  # row positions in the events frame
    test: list[int]
    test_start: dt.datetime  # window [test_start, test_end)
    test_end: dt.datetime


def walk_forward_folds(
    events: pl.DataFrame,
    *,
    test_span: dt.timedelta,
    embargo: dt.timedelta = ZERO,
    train_span: dt.timedelta | None = None,
    first_test_start: dt.datetime | None = None,
    min_train: int = 1,
    include_future: bool = False,
    purpose: str = "development",
    instrument: str = "EUR_USD",
    token: splits.UnsealToken | None = None,
    split: splits.SplitConfig = splits.SPLIT,
    t0: str = "t0",
    t1: str = "t1",
) -> Iterator[Fold]:
    """Yield chronological folds over `events` (columns t0, t1; tz-aware UTC).

    Test window [ts, te) holds events with ts <= t0 < te. Train set (row positions, ascending):
    - past: t1 < ts (strictly; an event whose t1 == ts overlaps the closed interval and is purged),
      and, if `train_span` is set, also t0 >= ts - train_span;
    - future (only if `include_future=True`): t0 >= te + embargo.
    EMBARGO APPLIES ONLY WITH include_future=True. In pure walk-forward (the default) no training
    event lies after the test window, so `embargo` has no effect there (it is validated but unused).
    Events with t1 >= ts that start before te are purged; with include_future, events starting in
    [te, te + embargo) are embargoed. Folds with an empty test set or < min_train train rows are
    skipped and do not consume an index. Complexity: O(n log n) setup, then per fold
    O(log n + train + test) via sorted arrays (not an O(n) Python scan).
    """
    if test_span <= ZERO or embargo < ZERO or (train_span is not None and train_span <= ZERO):
        raise ValueError("test_span/train_span must be positive and embargo non-negative")
    if include_future and train_span is not None:
        raise ValueError("include_future is only defined for expanding train windows")
    splits.guard(events, purpose, instrument=instrument, token=token, split=split, time_cols=(t0, t1))
    if events.height == 0:
        return
    s_ns = events[t0].dt.epoch("ns").to_numpy()  # exact for any time unit; UTC instants
    e_ns = events[t1].dt.epoch("ns").to_numpy()
    if bool((e_ns < s_ns).any()):
        raise ValueError("every event needs t1 >= t0")
    last = events[t0].max()
    ts = first_test_start or events[t0].min() + test_span
    # Sort once; each fold is then O(log n + output) instead of an O(n) scan.
    by_start, by_end = np.argsort(s_ns, kind="stable"), np.argsort(e_ns, kind="stable")
    sorted_starts, sorted_ends = s_ns[by_start], e_ns[by_end]
    idx = 0
    while ts <= last:
        te = ts + test_span
        ts_n, te_n = _ns(ts), _ns(te)
        a, b = np.searchsorted(sorted_starts, [ts_n, te_n], side="left")
        test = np.sort(by_start[a:b])  # ts <= start < te
        past = by_end[: np.searchsorted(sorted_ends, ts_n, side="left")]  # end < ts (purged)
        if train_span is not None:
            past = past[s_ns[past] >= _ns(ts - train_span)]
        parts = [past]
        if include_future:  # start >= te + embargo; cannot overlap the test window
            parts.append(by_start[np.searchsorted(sorted_starts, _ns(te + embargo), side="left") :])
        train = np.sort(np.concatenate(parts))  # past/future are disjoint; keep row order
        if test.size and train.size >= min_train:
            yield Fold(idx, train.tolist(), test.tolist(), ts, te)
            idx += 1
        ts = te


def average_uniqueness(
    t0s: Sequence[dt.datetime],
    t1s: Sequence[dt.datetime],
    grid: Sequence[dt.datetime],
    *,
    normalize: bool = False,
) -> list[float]:
    """Average uniqueness of each label over a sorted time grid (e.g. bar `ts_close` values).

    Label i covers grid points g with t0_i <= g <= t1_i. Raises if a label covers no grid point.
    With normalize=True weights are rescaled to sum to the number of labels (AFML convention).
    """
    n = len(grid)
    if any(grid[k] > grid[k + 1] for k in range(n - 1)):
        raise ValueError("grid must be sorted")
    spans = [(bisect_left(grid, a), bisect_right(grid, b)) for a, b in zip(t0s, t1s)]
    if any(hi <= lo for lo, hi in spans):
        raise ValueError("a label covers no grid point")
    diff = [0] * (n + 1)
    for lo, hi in spans:
        diff[lo] += 1
        diff[hi] -= 1
    prefix = [0.0]  # prefix[k] = sum of 1/c over grid[:k]
    c = 0
    for k in range(n):
        c += diff[k]
        prefix.append(prefix[-1] + (1.0 / c if c else 0.0))
    out = [(prefix[hi] - prefix[lo]) / (hi - lo) for lo, hi in spans]
    if normalize and out:
        scale = len(out) / sum(out)
        out = [w * scale for w in out]
    return out
