import datetime as dt
import json
import random

import polars as pl
import pytest

from tcn_alpha.config import data_dir
from tcn_alpha.data import bars, candles
from tcn_alpha.live import stream
from tcn_alpha.smc.core import run_detector
from tcn_alpha.smc.suite import DETECTORS

UTC = dt.timezone.utc


def synthetic_s5(start: dt.datetime, days: int, seed: int = 3, gap_p: float = 0.15) -> pl.DataFrame:
    """Random-walk S5 bid/ask candles with random missing candles (like real quiet periods)."""
    rng = random.Random(seed)
    rows, p = [], 1.1
    t, end = start, start + dt.timedelta(days=days)
    while t < end:
        if rng.random() > gap_p:
            o = p
            c = o + rng.gauss(0, 0.00004)
            h, l = max(o, c) + rng.random() * 3e-5, min(o, c) - rng.random() * 3e-5
            sp = 0.00008 + rng.random() * 0.00004
            rows.append({"ts": t, **{f"bid_{k}": v for k, v in zip("ohlc", (o, h, l, c))},
                         **{f"ask_{k}": v + sp for k, v in zip("ohlc", (o, h, l, c))}, "volume": rng.randint(1, 9)})
            p = c
        t += stream.S5
    df = pl.DataFrame(rows).with_columns(pl.col("ts").cast(pl.Datetime("us", "UTC")))
    return candles.with_flags(df)


def replay_live(s5: pl.DataFrame, tfs, names=None, seed: int = 7):
    """Feed candles through the live engine in random-size chunks, as a poller would deliver them."""
    eng = stream.LiveEngine(tfs, names=names)
    rng = random.Random(seed)
    out, i, n = [], 0, s5.height
    while i < n:
        k = rng.randint(1, 900)
        chunk = s5.slice(i, k)
        i += k
        # completeness may run ahead of the last candle (quiet market) but never past the next undelivered one
        watermark = chunk["ts"][-1] + stream.S5 + dt.timedelta(seconds=5 * rng.randint(0, 3))
        if i < n:
            watermark = min(watermark, s5["ts"][i])
        out += eng.ingest(chunk, watermark)
    out += eng.ingest(s5.head(0), s5["ts"][-1] + dt.timedelta(days=8))  # flush every open bucket (week-safe)
    return out


def live_bars(out, tf) -> pl.DataFrame:
    return pl.DataFrame([lb.bar for lb in out if lb.tf == tf], infer_schema_length=None)


def assert_steps_equal(out, tf, batch_bars, names):
    live = [lb for lb in out if lb.tf == tf]
    for n in names:
        ref = run_detector(DETECTORS[n](tf), batch_bars).steps
        got = [lb.steps[n] for lb in live]
        assert len(got) == len(ref), n
        for a, b in zip(got, ref):
            assert a.events == b.events, n
            assert a.state_updates == b.state_updates, n
            fa = pl.DataFrame([a.features], infer_schema_length=None)
            fb = pl.DataFrame([b.features], infer_schema_length=None)
            assert fa.columns == fb.columns, n
            for c in fa.columns:
                x, y = fa[c], fb[c]
                if x.dtype.is_float():
                    x, y = x.fill_nan(None), y.fill_nan(None)
                assert x.equals(y), (n, c)


TFS = ["M1", "M5", "M15", "H1", "H4", "D", "W"]


def test_live_bars_identical_to_batch_across_a_weekend():
    s5 = synthetic_s5(dt.datetime(2015, 3, 4, 20, tzinfo=UTC), days=7)  # Wed -> Wed, crosses a weekend
    out = replay_live(s5, TFS, names=["swings"])
    for tf in TFS:
        assert live_bars(out, tf).equals(bars.make_bars(s5, tf)), tf
    times = [lb.bar["ts_close"] for lb in out]
    assert times == sorted(times)


def test_live_detector_steps_identical_to_batch():
    s5 = synthetic_s5(dt.datetime(2015, 3, 9, 0, tzinfo=UTC), days=3, seed=11)
    names = list(DETECTORS)
    out = replay_live(s5, ["M5", "H1"], names=names, seed=5)
    for tf in ("M5", "H1"):
        assert_steps_equal(out, tf, bars.make_bars(s5, tf), names)


def test_real_data_identity_over_dst_week():
    lo, hi = dt.date(2010, 3, 10), dt.date(2010, 3, 17)  # US DST starts 2010-03-14 (development years)
    s5 = candles.load(data_dir(), "EUR_USD", "S5", lo, hi)
    if s5.height == 0:
        pytest.skip("EUR_USD 2010 candles not on disk")
    out = replay_live(s5, ["M5", "H1", "H4", "D"], names=["swings"], seed=2)
    for tf in ("M5", "H1", "H4", "D"):
        assert live_bars(out, tf).equals(bars.make_bars(s5, tf)), tf
    # every detector, on the entry timeframe the suite runs (sessions refuse H4/D by design)
    out_m5 = replay_live(s5, ["M5"], names=list(DETECTORS), seed=4)
    assert_steps_equal(out_m5, "M5", bars.make_bars(s5, "M5"), list(DETECTORS))


def test_late_candle_raises():
    b = stream.BarBuilder("M1")
    s5 = synthetic_s5(dt.datetime(2015, 3, 4, 12, tzinfo=UTC), days=1, gap_p=0)
    b.add(s5.head(12))
    assert b.advance(s5["ts"][11] + stream.S5)  # 12:00-12:01 finalized
    b2 = stream.BarBuilder("M1")
    b2.add(s5.slice(12, 1))
    b2.advance(s5["ts"][12] + dt.timedelta(minutes=5))  # 12:02 bucket finalized
    b2._last_ts = None  # pretend the order check passed, to reach the late-bucket guard
    with pytest.raises(stream.LateCandleError):
        b2.add(s5.head(1))


def test_out_of_order_and_off_session_inputs():
    b = stream.BarBuilder("M5")
    s5 = synthetic_s5(dt.datetime(2015, 3, 4, 12, tzinfo=UTC), days=1, gap_p=0)
    b.add(s5.slice(10, 5))
    with pytest.raises(ValueError, match="strictly increasing"):
        b.add(s5.slice(0, 5))
    sat = synthetic_s5(dt.datetime(2015, 3, 7, 12, tzinfo=UTC), days=1, gap_p=0)  # Saturday: off-session
    b3 = stream.BarBuilder("M5")
    assert b3.add(sat) == [] and b3.advance(sat["ts"][-1] + dt.timedelta(hours=1)) == []


class FakeClient:
    """Serves synthetic candles like OANDA's candles endpoint ([from, to), complete only, UNIX times)."""

    def __init__(self, s5: pl.DataFrame):
        self.s5, self.calls = s5, []

    def fetch_candles(self, inst, gran, lo, hi):
        self.calls.append((lo, hi))
        part = self.s5.filter((pl.col("ts").dt.epoch("s") >= lo) & (pl.col("ts").dt.epoch("s") < hi))
        cs = [{"complete": True, "volume": r["volume"], "time": f"{int(r['ts'].timestamp())}.000000000",
               "bid": {k: repr(r[f"bid_{k}"]) for k in "ohlc"}, "ask": {k: repr(r[f"ask_{k}"]) for k in "ohlc"}}  # exact floats
              for r in part.iter_rows(named=True)]
        return type("R", (), {"body": json.dumps({"instrument": inst, "granularity": gran, "candles": cs}).encode()})()


def test_poller_chunks_catch_up_and_keeps_grace():
    start = dt.datetime(2015, 3, 4, 0, tzinfo=UTC)
    s5 = synthetic_s5(start, days=1, gap_p=0)
    now = {"t": start + dt.timedelta(hours=13, seconds=17)}
    client = FakeClient(s5)
    poller = stream.CandlePoller(client, "EUR_USD", start, clock=lambda: now["t"])
    new, wm = poller.poll()
    assert wm == start + dt.timedelta(hours=13, seconds=0)  # 13:00:17 - 15 s grace, floored to 5 s
    assert all(hi - lo <= 6 * 3600 for lo, hi in client.calls) and len(client.calls) == 3
    assert new["ts"].max() < wm and new.height == 13 * 720
    now["t"] += dt.timedelta(seconds=30)
    new2, wm2 = poller.poll()
    assert new2["ts"].min() == wm and wm2 == wm + dt.timedelta(seconds=30)


def test_poller_feeds_engine_identically():
    start = dt.datetime(2015, 3, 4, 0, tzinfo=UTC)
    s5 = synthetic_s5(start, days=1, seed=9)
    now = {"t": start}
    poller = stream.CandlePoller(FakeClient(s5), "EUR_USD", start, clock=lambda: now["t"])
    eng, out = stream.LiveEngine(["M5"], names=["fvg"]), []
    while now["t"] < start + dt.timedelta(days=1, minutes=1):
        now["t"] += dt.timedelta(seconds=random.Random(now["t"].minute).choice([5, 10, 35, 300]))
        out += eng.ingest(*poller.poll())
    ref = bars.make_bars(s5, "M5")
    got = live_bars(out, "M5")
    assert got.equals(ref.head(got.height)) and got.height >= ref.height - 1
