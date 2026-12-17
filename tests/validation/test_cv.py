import datetime as dt
import random
import time

import polars as pl
import pytest

from tcn_alpha.data.splits import HoldoutViolation, SplitConfig, unseal
from tcn_alpha.validation import cv

UTC = dt.timezone.utc
H = dt.timedelta(hours=1)
D = dt.timedelta(days=1)
T0 = dt.datetime(2001, 1, 1, tzinfo=UTC)  # a Monday
S = SplitConfig(
    dt.datetime(2000, 1, 1, tzinfo=UTC), dt.datetime(2002, 1, 1, tzinfo=UTC),
    dt.datetime(2002, 1, 1, tzinfo=UTC), dt.datetime(2003, 1, 1, tzinfo=UTC),
    dt.datetime(2003, 1, 1, tzinfo=UTC),
)


def ev(rows):
    """rows: (start_offset_hours, length_hours) from T0."""
    return pl.DataFrame({"t0": [T0 + a * H for a, _ in rows], "t1": [T0 + (a + n) * H for a, n in rows]})


def folds(events, **kw):
    kw.setdefault("split", S)
    return list(cv.walk_forward_folds(events, **kw))


def regular(n=240, length=30):
    return ev([(i, length) for i in range(n)])  # hourly events, 30h horizons


def overlaps(a0, a1, b0, b1):
    return a0 <= b1 and b0 <= a1


@pytest.mark.parametrize("train_span", [None, 3 * D])
def test_no_train_event_overlaps_test_window_and_is_chronological(train_span):
    e = regular()
    fs = folds(e, test_span=2 * D, train_span=train_span, first_test_start=T0 + 3 * D)
    assert len(fs) >= 3
    t0s, t1s = e["t0"].to_list(), e["t1"].to_list()
    prev = None
    for f in fs:
        assert f.test and f.train
        for i in f.train:
            assert t1s[i] < f.test_start  # purged: ends before the window
            assert not overlaps(t0s[i], t1s[i], f.test_start, f.test_end - dt.timedelta(microseconds=1))
            if train_span:
                assert t0s[i] >= f.test_start - train_span
        assert all(f.test_start <= t0s[i] < f.test_end for i in f.test)
        if prev:
            assert f.test_start >= prev.test_end  # chronological, non-overlapping tests
        prev = f


def test_purge_is_actually_needed_and_exact():
    e = regular()
    f = folds(e, test_span=2 * D, first_test_start=T0 + 3 * D)[0]
    start = T0 + 3 * D
    # events at hour 72-30=42.. have t1 >= start: they must be dropped, hour 41 (t1=71) kept
    assert max(f.train) == 41 and 41 + 30 < 72
    assert 42 not in f.train and cv_t1(e, 42) == T0 + 72 * H == start


def cv_t1(e, i):
    return e["t1"][i]


def test_embargo_respected_with_future_training():
    e = regular(n=480, length=10)
    emb = 12 * H
    fs = folds(e, test_span=2 * D, embargo=emb, include_future=True, first_test_start=T0 + 5 * D)
    t0s, t1s = e["t0"].to_list(), e["t1"].to_list()
    assert fs
    for f in fs:
        future = [i for i in f.train if t0s[i] >= f.test_end]
        assert all(t0s[i] >= f.test_end + emb for i in future)
        for i in f.train:
            assert not overlaps(t0s[i], t1s[i], f.test_start, f.test_end - dt.timedelta(microseconds=1))
    assert any(t0s[i] >= f.test_end for f in fs for i in f.train), "future side should be used"
    # with no embargo, strictly more future events are used
    f0 = folds(e, test_span=2 * D, include_future=True, first_test_start=T0 + 5 * D)[0]
    assert len(f0.train) > len(fs[0].train)


def test_embargo_irrelevant_for_past_only():
    e = regular()
    a = folds(e, test_span=2 * D, first_test_start=T0 + 3 * D)
    b = folds(e, test_span=2 * D, embargo=5 * D, first_test_start=T0 + 3 * D)
    assert [f.train for f in a] == [f.train for f in b]


def test_event_crossing_fold_boundary_is_test_only_by_start():
    e = ev([(0, 5), (46, 6), (60, 1)])
    fs = folds(e, test_span=12 * H, first_test_start=T0 + 46 * H, min_train=1)
    f = fs[0]
    assert f.test == [1] and f.train == [0]  # starts at 46h, ends at 52h: crosses into next window
    # the crossing event is purged from the NEXT fold's train set when it overlaps that window
    nxt = folds(e, test_span=12 * H, first_test_start=T0 + 50 * H)[0]
    assert 1 not in nxt.train and nxt.test == [2]


def test_weekend_gap_skips_empty_windows():
    rows = [(i, 2) for i in range(0, 48)] + [(i, 2) for i in range(168, 216)]  # Mon-Tue, then next Mon-Tue
    fs = folds(ev(rows), test_span=D, first_test_start=T0 + D)
    starts = [f.test_start for f in fs]
    assert T0 + 3 * D not in starts and T0 + 5 * D not in starts  # empty days skipped
    assert starts == sorted(starts)
    assert all(f.test for f in fs)
    assert [f.index for f in fs] == list(range(len(fs)))  # indices stay contiguous


def test_empty_inputs_and_min_train():
    empty = pl.DataFrame({"t0": [], "t1": []}, schema={"t0": pl.Datetime("us", "UTC"), "t1": pl.Datetime("us", "UTC")})
    assert folds(empty, test_span=D) == []
    assert folds(regular(n=10), test_span=D, first_test_start=T0, min_train=1) == []  # no past => no train
    assert folds(regular(), test_span=D, first_test_start=T0 + 3 * D, min_train=10_000) == []


def test_bad_arguments():
    with pytest.raises(ValueError):
        folds(regular(), test_span=ZERO_)
    with pytest.raises(ValueError):
        folds(regular(), test_span=D, include_future=True, train_span=D)
    with pytest.raises(ValueError):
        folds(ev([(5, -1)]), test_span=D)


ZERO_ = dt.timedelta(0)


def test_sealed_data_blocked_even_through_label_end():
    sealed = dt.datetime(2003, 1, 1, tzinfo=UTC)
    e = pl.DataFrame({"t0": [sealed - 2 * H], "t1": [sealed + H]})
    with pytest.raises(HoldoutViolation):
        folds(e, test_span=D)
    e2 = pl.DataFrame({"t0": [sealed + H], "t1": [sealed + 2 * H]})
    assert folds(e2, test_span=D, token=unseal("test", S), purpose="holdout") == []


def test_non_eurusd_evaluation_blocked():
    with pytest.raises(HoldoutViolation):
        folds(regular(), test_span=D, purpose="evaluation", instrument="GBP_USD")


def test_average_uniqueness_hand_computed():
    # grid 0..5; A=[0,2], B=[1,3], C=[3,4]
    # concurrency: t0=1 t1=2 t2=2 t3=2 t4=1 t5=0
    # A=(1+.5+.5)/3=2/3, B=(.5+.5+.5)/3=.5, C=(.5+1)/2=.75
    g = [T0 + k * H for k in range(6)]
    u = cv.average_uniqueness([g[0], g[1], g[3]], [g[2], g[3], g[4]], g)
    assert u == pytest.approx([2 / 3, 0.5, 0.75])
    w = cv.average_uniqueness([g[0], g[1], g[3]], [g[2], g[3], g[4]], g, normalize=True)
    assert sum(w) == pytest.approx(3) and w[0] / w[1] == pytest.approx((2 / 3) / 0.5)


def test_average_uniqueness_identical_and_disjoint():
    g = [T0 + k * H for k in range(4)]
    u = cv.average_uniqueness([g[0], g[0], g[3]], [g[1], g[1], g[3]], g)
    assert u == pytest.approx([0.5, 0.5, 1.0])


def test_average_uniqueness_errors():
    g = [T0 + k * H for k in range(3)]
    with pytest.raises(ValueError):
        cv.average_uniqueness([T0 + 5 * H], [T0 + 6 * H], g)
    with pytest.raises(ValueError):
        cv.average_uniqueness([g[0]], [g[1]], g[::-1])


# ---- equivalence with the original O(n)-per-fold algorithm, and scaling ----
def _reference_folds(events, *, test_span, embargo=cv.ZERO, train_span=None, first_test_start=None,
                     min_train=1, include_future=False):
    """Verbatim copy of the pre-optimisation selection logic (the oracle)."""
    if events.height == 0:
        return []
    starts, ends = events["t0"].to_list(), events["t1"].to_list()
    last = max(starts)
    ts = first_test_start or min(starts) + test_span
    out, idx = [], 0
    while ts <= last:
        te = ts + test_span
        test = [i for i, s in enumerate(starts) if ts <= s < te]
        lo = ts - train_span if train_span is not None else None
        train = [
            i for i in range(len(starts))
            if (ends[i] < ts and (lo is None or starts[i] >= lo))
            or (include_future and starts[i] >= te + embargo)
        ]
        if test and len(train) >= min_train:
            out.append((idx, train, test, ts, te))
            idx += 1
        ts = te
    return out


def _as_tuples(fs):
    return [(f.index, f.train, f.test, f.test_start, f.test_end) for f in fs]


def _random_events(rng, n, grid_hours):
    # integer-hour grid => many exact ties between t1 / t0 / window boundaries; unsorted rows;
    # long and zero-length labels; weekend-style gaps.
    rows = []
    for _ in range(n):
        a = rng.randrange(grid_hours)
        if 40 < a % 168 < 60:
            a += 20
        rows.append((a, rng.choice([0, 0, 1, 5, 24, 48, 100, 300])))
    return ev(rows)


@pytest.mark.parametrize("seed", range(12))
def test_matches_reference_on_random_overlapping_labels(seed):
    rng = random.Random(seed)
    e = _random_events(rng, rng.choice([1, 2, 30, 300]), 24 * 20)
    kw_sets = [
        dict(test_span=D),
        dict(test_span=12 * H, min_train=5),
        dict(test_span=2 * D, train_span=3 * D),
        dict(test_span=D, train_span=D, first_test_start=T0 + 5 * D),
        dict(test_span=D, include_future=True, embargo=dt.timedelta(0)),
        dict(test_span=D, include_future=True, embargo=6 * H),
        dict(test_span=D, include_future=True, embargo=D, min_train=3, first_test_start=T0 + D),
        dict(test_span=6 * H, embargo=2 * D),  # embargo ignored without include_future
    ]
    for kw in kw_sets:
        assert _as_tuples(folds(e, **kw)) == _reference_folds(e, **kw), kw


def test_matches_reference_edge_cases_ties_and_empty():
    # t1 == test start is purged (strict <); t0 == te is in the next test window; t0 == te+embargo kept.
    e = ev([(0, 24), (0, 23), (24, 0), (48, 0), (47, 1), (72, 5), (96, 0)])
    for kw in (
        dict(test_span=D, first_test_start=T0 + D),
        dict(test_span=D, first_test_start=T0 + D, include_future=True, embargo=D),
        dict(test_span=D, first_test_start=T0 + D, include_future=True),
        dict(test_span=D, first_test_start=T0 + 10 * D),  # beyond last t0: no folds
        dict(test_span=H, first_test_start=T0 + 100 * H, min_train=99),  # no fold survives min_train
    ):
        assert _as_tuples(folds(e, **kw)) == _reference_folds(e, **kw), kw
    f = folds(e, test_span=D, first_test_start=T0 + D)[0]
    assert 0 not in f.train and 1 in f.train  # t1 == ts purged, t1 == ts - 1h kept
    assert folds(ev([]), test_span=D) == []
    assert folds(ev([(0, 1)]), test_span=D) == []  # single event: ts = t0 + span > last


def test_scales_to_many_events_and_folds():
    n = 100_000  # ~347 days from T0: stays inside the development range of S
    t0 = [T0 + dt.timedelta(minutes=5 * i) for i in range(n)]
    e = pl.DataFrame({"t0": t0, "t1": [t + dt.timedelta(hours=3) for t in t0]})
    span = dt.timedelta(minutes=5 * n) / 50
    t = time.perf_counter()
    fs = list(cv.walk_forward_folds(e, test_span=span, split=S, include_future=True,
                                    embargo=H, first_test_start=T0 + span))
    dt_s = time.perf_counter() - t
    assert len(fs) >= 45
    assert dt_s < 10, dt_s  # old scan took tens of seconds here
