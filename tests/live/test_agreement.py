import datetime as dt
import random

import polars as pl
import pytest

from tcn_alpha.data import candles
from tcn_alpha.live import agreement, stream

UTC = dt.timezone.utc
INST = "EUR_USD"
TFS = ["M5", "H1"]
NAMES = ["swings", "fvg"]
D1, D2 = dt.date(2015, 3, 9), dt.date(2015, 3, 10)  # Mon, Tue
START = dt.datetime(2015, 3, 8, 21, tzinfo=UTC)  # Sunday open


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


@pytest.fixture(scope="module")
def s5():
    return synthetic_s5(START, days=3)  # Sun 21:00 -> Wed 21:00


def record(root, s5_live: pl.DataFrame, chunks: int = 700):
    rec = agreement.LiveRecorder(root, INST)
    eng = stream.LiveEngine(TFS, names=NAMES)
    n, i = s5_live.height, 0
    while i < n:
        chunk = s5_live.slice(i, chunks)
        i += chunks
        wm = chunk["ts"][-1] + stream.S5
        if i < n:
            wm = min(wm, s5_live["ts"][i])
        for lb in eng.ingest(chunk, wm):
            rec(lb)
    for lb in eng.ingest(s5_live.head(0), s5_live["ts"][-1] + dt.timedelta(days=8)):
        rec(lb)
    rec.flush()
    return rec


def loader(df):
    return lambda lo, hi: df


def check(root, day, df, **kw):
    return agreement.check_day(root, INST, day, TFS, NAMES, s5_loader=loader(df), **kw)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory, s5):
    root = tmp_path_factory.mktemp("drift")
    rec = record(root, s5)
    rec.flush()  # nothing buffered: second flush must be a no-op
    return root


def test_live_equals_reference_and_files_layout(recorded, s5):
    for day in (D1, D2):
        reps = check(recorded, day, s5)
        for tf, r in reps.items():
            assert r.ok and r.warming_total == 0, (day, tf, r.samples)
            assert all(v == 0 for v in r.counts.values())
        d = recorded / "drift" / INST / day.isoformat()
        for tf in TFS:
            for f in agreement.FRAMES:
                assert (d / f"{f}_{tf}.parquet").exists()
    live = agreement.read_live(recorded, INST, D1, "M5")
    assert live["bars"].height > 100 and live["features"].columns[0] == "ts_close"
    assert any(c.startswith("swings.") for c in live["features"].columns)
    assert not list((recorded / "drift").rglob("*.tmp"))


def test_flush_is_idempotent(tmp_path, s5):
    sub = s5.filter(pl.col("ts") < START + dt.timedelta(days=2))
    rec = record(tmp_path, sub)
    before = {p: pl.read_parquet(p) for p in (tmp_path / "drift").rglob("*.parquet")}
    assert before
    # re-record the same output: files must be unchanged (dedupe on keys)
    rec2 = record(tmp_path, sub)
    rec2.flush()
    for p, df in before.items():
        assert pl.read_parquet(p).equals(df), p
    assert all(r.ok for r in check(tmp_path, D1, sub).values())


def test_revised_candle_reported_as_bar_mismatch(recorded, s5):
    t = dt.datetime(2015, 3, 9, 10, 31, 20, tzinfo=UTC)
    idx = s5.with_row_index().filter(pl.col("ts") >= t)["index"][0]
    ts = s5["ts"][idx]
    revised = s5.with_columns(pl.when(pl.col("ts") == ts).then(pl.col("ask_h") + 0.001).otherwise(pl.col("ask_h")).alias("ask_h"))
    reps = check(recorded, D1, revised)
    for tf, r in reps.items():
        assert not r.ok, tf
        assert r.counts["bar_mismatches"] >= 1, (tf, r.counts)  # counted per differing cell (ask_h and derived columns)
        assert len({x[0] for x in r.samples["bar_mismatches"]}) == 1  # exactly one bar affected
        assert any(s[1] == "ask_h" for s in r.samples["bar_mismatches"])
        assert r.counts["bars_only_live"] == r.counts["bars_only_ref"] == 0
    # the next day's BARS are untouched (detector state may legitimately carry the revision forward)
    assert all(r.counts["bar_mismatches"] == 0 for r in check(recorded, D2, revised).values())


def test_missing_candle_in_live_detected(tmp_path, s5):
    day_rows = s5.filter((pl.col("ts") >= dt.datetime(2015, 3, 9, 12, tzinfo=UTC)) & (pl.col("ts") < dt.datetime(2015, 3, 9, 12, 30, tzinfo=UTC)))
    drop = day_rows["ts"][len(day_rows) // 2]
    record(tmp_path, s5.filter(pl.col("ts") != drop))
    reps = check(tmp_path, D1, s5)
    for tf, r in reps.items():
        assert not r.ok, tf
        assert r.counts["bar_mismatches"] >= 1, (tf, r.counts)


def test_late_live_start_is_warming_not_failure(tmp_path, s5):
    mid = dt.datetime(2015, 3, 9, 12, tzinfo=UTC)
    record(tmp_path, s5.filter(pl.col("ts") >= mid))
    strict = check(tmp_path, D1, s5)
    assert not strict["M5"].ok and strict["M5"].counts["bars_only_ref"] > 0
    # bars are history-independent: after the start they agree exactly; pre-start rows are only "warming"
    tol = check(tmp_path, D1, s5, warmup_ok_from=mid + dt.timedelta(hours=1))  # first full H1 bar closes 13:00
    for tf, r in tol.items():
        assert r.counts["bars_only_ref"] == r.counts["bars_only_live"] == r.counts["bar_mismatches"] == 0, (tf, r.counts)
        assert r.warming["bars_only_ref"] > 0
    # detector state after a cold start legitimately differs; once the whole day is declared warm everything is ok
    late = check(tmp_path, D1, s5, warmup_ok_from=dt.datetime(2015, 3, 10, tzinfo=UTC))
    assert all(r.ok and r.warming_total > 0 for r in late.values())


def test_default_loader_uses_candles_load(tmp_path, monkeypatch, s5):
    seen = []

    def fake_load(root, inst, gran, lo, hi):
        seen.append((root, inst, gran, lo, hi))
        return s5

    monkeypatch.setattr(agreement.candles, "load", fake_load)
    sub = s5.filter(pl.col("ts") < START + dt.timedelta(days=2))
    record(tmp_path, sub)
    reps = agreement.check_day(tmp_path, INST, D1, ["M5"], NAMES, warmup_days=2)
    assert reps["M5"].ok
    assert seen == [(tmp_path, INST, "S5", D1 - dt.timedelta(days=2), D2)]


def test_compare_nan_safe():
    t = dt.datetime(2015, 3, 9, 1, tzinfo=UTC)
    a = {"bars": pl.DataFrame({"ts_close": [t], "x": [float("nan")]}), "events": pl.DataFrame(), "updates": pl.DataFrame(),
         "features": pl.DataFrame({"ts_close": [t], "d.f": [None]}, schema={"ts_close": pl.Datetime("us", "UTC"), "d.f": pl.Float64})}
    b = {**a, "bars": pl.DataFrame({"ts_close": [t], "x": [None]}, schema={"ts_close": pl.Datetime("us", "UTC"), "x": pl.Float64}),
         "features": pl.DataFrame({"ts_close": [t], "d.f": [float("nan")]})}
    assert agreement.compare(a, b).ok
