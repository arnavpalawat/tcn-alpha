"""P4.1 dataset builder. SYNTHETIC DATA ONLY (bars/features built here; no real data is read)."""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from tcn_alpha.models import dataset as dsm
from tcn_alpha.models.contract import UTC_US
from tcn_alpha.research import premise as pm
from tcn_alpha.smc.testing import random_bars

UTC = dt.timezone.utc
START = dt.datetime(2014, 1, 6, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("TCN_ALPHA_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("TCN_ALPHA_ROOT", str(tmp_path / "root"))


def market(seed=0, n=2400, stride=7, horizon=12, k=3):
    rng = np.random.default_rng(seed)
    bars = random_bars(n, seed=seed, start=START, minutes=60)
    ts = bars["ts_close"]
    feats = pl.DataFrame({"ts_close": ts, **{f"c{j}": rng.standard_normal(n) for j in range(k)},
                          "sess_kz_asia": rng.integers(0, 2, n).astype(float)})
    b = np.arange(5, n - horizon - 2, stride)  # first few candidates have < window bars of history
    win = rng.random(b.size) < 0.5
    cand = pl.DataFrame({
        "candidate_id": [f"k{i}" for i in range(b.size)], "known_at": ts.gather(b), "tf": "H1",
        "direction": rng.choice([-1, 1], b.size).astype(np.int8), "label": np.where(win, 1, -1),
        "ret_R": np.where(win, 1.0, -1.0), "t0": ts.gather(b + 1), "t1": ts.gather(b + 1 + horizon), "censored": False,
    })
    return bars, feats, cand


def cut(bars, feats, ka):
    return bars.filter(pl.col("ts_close") <= ka), feats.filter(pl.col("ts_close") <= ka)


def test_truncation_rows_identical_on_data_cut_at_known_at():
    bars, feats, cand = market(1)
    full = dsm.build_dataset(cand, bars, feats, window=24)
    ids = full.meta["candidate_id"].to_list()
    for r in (3, 60, 200, len(ids) - 1):
        ka = full.meta["known_at"][r]
        b2, f2 = cut(bars, feats, ka)
        one = dsm.build_dataset(cand.filter(pl.col("candidate_id") == ids[r]), b2, f2, window=24)
        assert one.meta.height == 1
        for a in ("concepts", "context", "windows"):
            assert np.array_equal(getattr(one, a)[0], getattr(full, a)[r], equal_nan=True), a


def test_asof_join_takes_last_bar_at_or_before_known_at():
    bars, feats, cand = market(2)
    # shift known_at off the bar grid: 10 min after a bar close must still pick that bar, not the next
    c = cand.with_columns(known_at=pl.col("known_at") + dt.timedelta(minutes=10))
    ds = dsm.build_dataset(c, bars, feats, window=8)
    ts = bars["ts_close"].to_list()
    base = dsm.build_dataset(cand, bars, feats, window=8)
    assert np.array_equal(ds.concepts, base.concepts, equal_nan=True)
    assert np.array_equal(ds.windows, base.windows)
    # and a known_at one microsecond before a bar close excludes that bar
    r = 50
    ka = cand["known_at"][r] - dt.timedelta(microseconds=1)
    d1 = dsm.build_dataset(cand[r:r + 1].with_columns(known_at=pl.lit(ka).cast(UTC_US)), bars, feats, window=8)
    i = ts.index(cand["known_at"][r])
    expect = np.asarray(feats.select(["c0", "c1", "c2"]).row(i - 1), dtype=np.float32)
    assert np.array_equal(d1.concepts[0], expect)


def test_window_ends_at_asof_bar_and_is_scale_free():
    bars, feats, cand = market(3)
    ds = dsm.build_dataset(cand, bars, feats, window=16)
    bf = dsm.bar_features(bars)
    ts = bars["ts_close"].to_list()
    for r in (10, 100):
        i = ts.index(ds.meta["known_at"][r])
        assert np.array_equal(ds.windows[r], bf[i - 15:i + 1].astype(np.float32))
    k = 7.0
    scaled = bars.with_columns([(pl.col(c) * k) for c in bars.columns if c.startswith(("mid_", "bid_", "ask_", "spread_"))])
    ds2 = dsm.build_dataset(cand, scaled, feats, window=16)
    assert np.allclose(ds.windows, ds2.windows, atol=1e-4)
    assert ds.windows.shape == (ds.meta.height, 16, len(dsm.WINDOW_FEATURES))


def test_left_padding_is_zero_with_mask_zero():
    bars, feats, cand = market(4)
    ds = dsm.build_dataset(cand, bars, feats, window=64)
    first = ds.windows[0]  # candidate on bar 5: only 6 bars exist
    assert (first[:58] == 0).all() and (first[:, -1][:58] == 0).all()
    assert ds.windows[-1][:, -1].all()


def test_censored_and_unlabelled_rows_dropped():
    bars, feats, cand = market(5)
    c2 = cand.with_columns(censored=pl.Series([i % 10 == 0 for i in range(cand.height)]),
                           ret_R=pl.when(pl.int_range(pl.len()) % 7 == 0).then(None).otherwise(pl.col("ret_R")))
    ds = dsm.build_dataset(c2, bars, feats, window=8)
    bad = {f"k{i}" for i in range(cand.height) if i % 10 == 0 or i % 7 == 0}
    assert not bad & set(ds.meta["candidate_id"].to_list()) and ds.meta.height == cand.height - len(bad)
    assert ds.meta["known_at"].is_sorted() and ds.meta["weight"].is_between(0, 1).all()


def test_folds_purged_and_embargoed():
    bars, feats, cand = market(6, n=24 * 600, stride=5, horizon=40)  # horizon > stride: overlapping labels
    ds = dsm.build_dataset(cand, bars, feats, window=8)
    emb = dt.timedelta(days=3)
    fs = dsm.folds(ds, test_span=dt.timedelta(days=90), embargo=emb, min_train=50)
    assert len(fs) >= 4
    t0, t1 = ds.meta["t0"].to_list(), ds.meta["t1"].to_list()
    for f in fs:
        assert min(t0[i] for i in f.test) >= f.test_start and max(t0[i] for i in f.test) < f.test_end
        assert max(t1[i] for i in f.train) < f.test_start  # no train label reaches the test window
    fi = dsm.folds(ds, test_span=dt.timedelta(days=90), embargo=emb, min_train=50, include_future=True)
    for f in fi:
        tr = set(f.train)
        assert not tr & set(f.test)
        for i in tr:  # train is either entirely before the test window, or starts at/after test_end + embargo
            assert t1[i] < f.test_start or t0[i] >= f.test_end + emb
