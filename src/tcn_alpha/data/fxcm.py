"""FXCM public M1 bid/ask candles: independent cross-check source (QA only, never training data).

URL  https://candledata.fxcorporate.com/m1/<SYMBOL>/<YYYY>/<WEEK>.csv.gz  (FXCM's public market-data
     store, published for scripted download; data from 2012).
Body gzip CSV: DateTime (MM/DD/YYYY HH:MM:SS.fff), BidOpen..BidClose, AskOpen..AskClose.
     Week 10 of 2015 starts "03/08/2015 21:00" = Sunday 17:00 New York on the first day of US DST,
     so DateTime reads as the UTC candle OPEN time. The cross-check's clock-shift test verifies it.
Files are stored as downloaded under data/external/fxcm/m1/<SYMBOL>/<YYYY>/<WEEK>.csv.gz.
"""

from __future__ import annotations

import gzip
import io
import random
import time
from pathlib import Path
from typing import Callable

import polars as pl

from tcn_alpha.data.oanda import urllib_transport

BASE = "https://candledata.fxcorporate.com/m1"
FIRST_YEAR = 2012


def rel_path(symbol: str, year: int, week: int) -> str:
    return f"{symbol}/{year:04d}/{week}.csv.gz"


def parse(blob: bytes) -> pl.DataFrame:
    """M1 candles keyed by close label `ts_close` (= open + 1 min), with bid/ask OHLC and mid_c."""
    df = pl.read_csv(io.BytesIO(gzip.decompress(blob)))
    expected = ["DateTime", "BidOpen", "BidHigh", "BidLow", "BidClose", "AskOpen", "AskHigh", "AskLow", "AskClose"]
    if df.columns != expected:
        raise ValueError(f"unexpected FXCM columns {df.columns}")
    return (
        df.with_columns(pl.col("DateTime").str.to_datetime("%m/%d/%Y %H:%M:%S%.f", time_unit="us").dt.replace_time_zone("UTC"))
        .with_columns(pl.col("DateTime").dt.offset_by("1m").alias("ts_close"))
        .with_columns(((pl.col("BidClose") + pl.col("AskClose")) / 2).alias("mid_c"))
        .select("ts_close", pl.col("DateTime").alias("ts_open"), "mid_c", *expected[1:])
        .sort("ts_close")
    )


def sample_weeks(years: range, seed: int = 20261217) -> list[tuple[int, int]]:
    """One (year, week) per year, seeded; weeks 3-49 avoid the year-end holidays."""
    rng = random.Random(seed)
    return [(y, rng.randint(3, 49)) for y in years if y >= FIRST_YEAR]


def download(root: Path, symbol: str, weeks: list[tuple[int, int]], rps: float = 0.5,
             transport=urllib_transport, sleep: Callable[[float], None] = time.sleep) -> dict[str, int]:
    out = {"fetched": 0, "skipped": 0}
    for year, week in weeks:
        path = root / "external" / "fxcm" / "m1" / rel_path(symbol, year, week)
        if path.exists():
            out["skipped"] += 1
            continue
        status, _, body = transport(f"{BASE}/{rel_path(symbol, year, week)}", {"User-Agent": "tcn-alpha-data/0.1"}, 60.0)
        sleep(1.0 / rps)
        if status != 200:
            raise RuntimeError(f"HTTP {status} for FXCM {rel_path(symbol, year, week)}")
        parse(body)  # validate before storing
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(body)
        tmp.replace(path)
        out["fetched"] += 1
    return out
