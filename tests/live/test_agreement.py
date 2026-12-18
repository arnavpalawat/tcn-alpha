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
