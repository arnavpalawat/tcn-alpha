"""P2.6 time/vol PIVOT experiment (d-0c31 d): SYNTHETIC bars only, dates 2015-2016 (development years)."""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

from tcn_alpha.research import detector_experiments as de
from tcn_alpha.research import time_vol as tv

UTC = dt.timezone.utc
LON = ZoneInfo("Europe/London")
PIP = 1e-4


def make_bars(days=150, seed=0, start=dt.date(2015, 1, 5), boost=1.0, drift=0.0, spread=0.0001):
    """M5 bars Mon-Fri 24h. `boost` multiplies vol in 08:00-09:00 London; `drift` (pips/bar) continues the sign of the
    first bar after 08:00 London over the next 11 bars."""
    r = np.random.default_rng(seed)
    ts, c, prev, d = [], [], 1.10, start
    while len(ts) < days * 288:
        if d.weekday() < 5:
            lo = dt.datetime(d.year, d.month, d.day, 8, tzinfo=LON).astimezone(UTC)
            sgn = 0
            for k in range(288):
                t = dt.datetime(d.year, d.month, d.day, tzinfo=UTC) + dt.timedelta(minutes=5 * (k + 1))
                in_w = 0 <= (t - lo).total_seconds() < 3600
                step = r.normal(0, 1.0) * (boost if in_w else 1.0)
                if (t - lo) == dt.timedelta(minutes=5):  # first bar after the open
                    sgn = 1 if step > 0 else -1
                elif sgn and dt.timedelta(minutes=5) < (t - lo) <= dt.timedelta(minutes=60):
                    step += sgn * drift
                prev = prev + step * PIP
                ts.append(t), c.append(prev)
        d += dt.timedelta(days=1)
    c = np.array(c)
    o = np.concatenate([[c[0]], c[:-1]])
    return pl.DataFrame({"ts_close": ts, "mid_o": o, "mid_h": np.maximum(o, c) + 3e-5, "mid_l": np.minimum(o, c) - 3e-5,
                         "mid_c": c, "bid_c": c - spread / 2, "ask_c": c + spread / 2}).with_columns(
        pl.col("ts_close").cast(pl.Datetime("us", "UTC")))


def run(bars, **kw):
    kw.setdefault("n_boot", 400)
    return tv.time_vol_experiment(bars, None, de.constant_cost(0.6), log=False, **kw)


def brow(res, bucket, h):
    return res.buckets.filter((pl.col("bucket") == bucket) & (pl.col("horizon") == h)).row(0, named=True)


def test_dst_correct_london_open_anchor():
    b = tv.build_buckets(dt.datetime(2015, 3, 20, tzinfo=UTC), dt.datetime(2015, 4, 5, tzinfo=UTC), None)["london_open"]
    st = {dt.datetime.fromtimestamp(s, UTC) for s in b[:, 0]}
    assert dt.datetime(2015, 3, 24, 8, tzinfo=UTC) in st  # UK still GMT (US already DST)
    assert dt.datetime(2015, 3, 31, 7, tzinfo=UTC) in st  # UK BST from 29 Mar
    ny = tv.build_buckets(dt.datetime(2015, 3, 1, tzinfo=UTC), dt.datetime(2015, 3, 20, tzinfo=UTC), None)["kz_london"]
    s2 = {dt.datetime.fromtimestamp(s, UTC) for s in ny[:, 0]}
    assert dt.datetime(2015, 3, 5, 7, tzinfo=UTC) in s2 and dt.datetime(2015, 3, 12, 6, tzinfo=UTC) in s2  # NY DST 8 Mar


def test_window_exact_values():
    ba = de.BarArrays.from_frame(make_bars(days=3, seed=1, spread=0.0002))
    ser = tv._Series(ba, de.constant_cost(0.5))
    s = int(ba.ts[100].timestamp())
    w = ser.windows(np.array([s]), 30)
    assert w["abs_move"][0] == pytest.approx(abs(ba.mid_c[106] - ba.mid_c[100]) / PIP)
    assert w["cost_exec"][0] == pytest.approx(2.0) and w["cost_model"][0] == 0.5


def test_planted_vol_effect_detected_and_survives():
    res = run(make_bars(seed=3, boost=4.0))
    r = brow(res, "london_open", 30)
    assert r["diff"] > 0 and r["q"] < 0.05 and r["ratio_exec"] >= 1.5 and r["survives"]
    assert res.pivot_survives and "PIVOT test (time/vol buckets): survives" in tv.render_markdown(res)
    both = res.pivot_survives and res.directional_survives  # overall PIVOT needs BOTH (user decision)
    want = "survives" if both else "does not survive"
    assert f"PIVOT test (overall, both required): {want}" in tv.render_markdown(res)
    assert r["same_sign"] is None  # 2015-only data: the pre-2013 era is empty


def test_era_split_same_sign_when_data_straddles_2013():
    res = run(make_bars(days=120, seed=4, start=dt.date(2012, 10, 1), boost=4.0))
    r = brow(res, "london_open", 30)
    assert r["diff_pre"] > 0 and r["diff_post"] > 0 and r["same_sign"] is True


def test_power_and_false_positive_rate_over_seeds():
    seeds = range(12)
    hits = [brow(run(make_bars(days=100, seed=s, boost=2.5)), "london_open", 60)["survives"] for s in seeds]
    fps = [run(make_bars(days=100, seed=100 + s)).pivot_survives for s in seeds]
    print("power", sum(hits) / len(hits), "false-positive (any bucket)", sum(fps) / len(fps))
    assert sum(hits) / len(hits) >= 0.8
    assert sum(fps) / len(fps) <= 0.2  # BH over ~22 tests: family-wise rate near alpha


def test_directional_planted_and_null():
    on = run(make_bars(seed=5, drift=0.8, spread=0.0001))
    d = on.directional.filter(pl.col("horizon") == 60).row(0, named=True)
    assert d["mean_exec"] > 0.5 and d["q"] < 0.05 and d["survives"] and on.directional_survives
    off = run(make_bars(seed=6))
    assert not off.directional_survives
    assert off.directional["mean_exec"].max() < 0  # random walk pays the spread


def test_directional_entry_is_after_signal_bar():
    ba = de.BarArrays.from_frame(make_bars(days=3, seed=2))
    ser = tv._Series(ba, de.constant_cost(0.0))
    anchors = np.array([int(ba.ts[300].timestamp())])
    t = tv.directional_trades(ser, anchors, 30)
    sig, ent, ex = 301, 302, 306
    d = np.sign(ba.mid_c[sig] - ba.mid_o[sig])
    want = (ba.bid_c[ex] - ba.ask_c[ent]) / PIP if d > 0 else (ba.bid_c[ent] - ba.ask_c[ex]) / PIP
    assert t["exec_pips"][0] == pytest.approx(want)


def test_sealed_guard_and_explicit_log_path(tmp_path):
    late = make_bars(days=5, seed=1, start=dt.date(2024, 3, 4))
    with pytest.raises(ValueError, match="development years only"):
        tv.time_vol_experiment(late, None, de.constant_cost(0.6), n_boot=10, log=False)
    b = make_bars(days=30, seed=1)
    with pytest.raises(ValueError, match="explicit log_path"):
        tv.time_vol_experiment(b, None, de.constant_cost(0.6), n_boot=10)
    log = tmp_path / "t.jsonl"
    res = tv.time_vol_experiment(b, None, de.constant_cost(0.6), n_boot=10, log_path=log, min_n=5)
    from tcn_alpha.validation import trials
    assert len(trials.read_trials(tv.EXPERIMENT, log_path=log)) == res.meta["n_tests"]


def test_news_bucket_uses_scheduled_lead():
    ev = pl.DataFrame({"ts": [dt.datetime(2015, 2, 6, 13, 30, tzinfo=UTC)] * 1, "scheduled": [True]}).with_columns(
        pl.col("ts").cast(pl.Datetime("us", "UTC")))
    iv = tv.build_buckets(dt.datetime(2015, 2, 1, tzinfo=UTC), dt.datetime(2015, 2, 10, tzinfo=UTC), ev)["news"]
    assert iv[0, 1] - iv[0, 0] == 45 * 60
