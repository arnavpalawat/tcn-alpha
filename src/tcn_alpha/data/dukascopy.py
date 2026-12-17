"""Dukascopy tick files: QA cross-check reference only (never training data).

Format, verified 2026-12-17 against a downloaded file and OANDA prices for the same hour:
URL  https://datafeed.dukascopy.com/datafeed/<SYM>/<YYYY>/<MM-1, zero-based>/<DD>/<HH>h_ticks.bi5
Body LZMA ("alone") stream of 20-byte big-endian records:
     uint32 ms since the hour (UTC), uint32 ask, uint32 bid (price × 10^digits), float32 ask_vol, float32 bid_vol
An empty body means no ticks that hour.

Files are stored under data/external/dukascopy/ mirroring the URL path, exactly as downloaded.
"""

from __future__ import annotations

import datetime as dt
import lzma
import struct
import time
import urllib.error
from pathlib import Path
from typing import Callable

import polars as pl

from tcn_alpha.data.oanda import urllib_transport

BASE = "https://datafeed.dukascopy.com/datafeed"
POINT = {"EURUSD": 1e5, "GBPUSD": 1e5, "USDJPY": 1e3}
RECORD = struct.Struct(">IIIff")


def rel_path(symbol: str, hour: dt.datetime) -> str:
    return f"{symbol}/{hour.year:04d}/{hour.month - 1:02d}/{hour.day:02d}/{hour.hour:02d}h_ticks.bi5"


def decode(blob: bytes, symbol: str, hour: dt.datetime) -> pl.DataFrame:
    schema = {"ts": pl.Datetime("us", "UTC"), "bid": pl.Float64, "ask": pl.Float64, "bid_vol": pl.Float64, "ask_vol": pl.Float64}
    if not blob:
        return pl.DataFrame(schema=schema)
    raw = lzma.decompress(blob)
    if len(raw) % RECORD.size:
        raise ValueError(f"{rel_path(symbol, hour)}: {len(raw)} bytes is not a multiple of {RECORD.size}")
    point = POINT[symbol]
    ms, ask, bid, av, bv = zip(*RECORD.iter_unpack(raw))
    if max(ms) >= 3_600_000:
        raise ValueError(f"{rel_path(symbol, hour)}: offset beyond the hour")
    base_us = int(hour.timestamp() * 1_000_000)
    return pl.DataFrame({
        "ts": [base_us + m * 1000 for m in ms], "bid": [b / point for b in bid], "ask": [a / point for a in ask],
        "bid_vol": list(bv), "ask_vol": list(av),
    }).with_columns(pl.from_epoch("ts", time_unit="us").dt.replace_time_zone("UTC")).select(list(schema))


def to_m1(ticks: pl.DataFrame) -> pl.DataFrame:
    """Close-labeled M1 mid closes (last tick of each minute), matching bars.ts_close."""
    return (
        ticks.sort("ts").with_columns(((pl.col("bid") + pl.col("ask")) / 2).alias("mid"))
        .with_columns(pl.col("ts").dt.truncate("1m").dt.offset_by("1m").alias("ts_close"))
        .group_by("ts_close", maintain_order=True).agg(pl.col("mid").last().alias("mid_c"), pl.len().alias("ticks"))
        .sort("ts_close")
    )


def download_hours(root: Path, symbol: str, hours: list[dt.datetime], rps: float = 1.0,
                   transport=urllib_transport, sleep: Callable[[float], None] = time.sleep,
                   max_consecutive_refusals: int = 5) -> dict[str, int]:
    """Polite, resumable fetch. Stops (raises) after repeated 429/503 instead of hammering."""
    out = {"fetched": 0, "skipped": 0, "empty": 0}
    refusals = 0
    for hour in hours:
        path = root / "external" / "dukascopy" / rel_path(symbol, hour)
        if path.exists():
            out["skipped"] += 1
            continue
        while True:
            try:
                status, _, body = transport(f"{BASE}/{rel_path(symbol, hour)}", {"User-Agent": "smc-ml-data/0.1"}, 30.0)
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                status, body = -1, b""  # timeouts are how the server throttles too
            sleep(1.0 / rps)
            if status == 200:
                refusals = 0
                break
            if status in (-1, 429, 503):
                refusals += 1
                if refusals >= max_consecutive_refusals:
                    raise RuntimeError(f"Dukascopy refused/timed out {refusals} times in a row (last {status}); stopping politely")
                sleep(60.0 * 2 ** (refusals - 1))
                continue
            raise RuntimeError(f"HTTP {status} for {rel_path(symbol, hour)}")
        decode(body, symbol, hour)  # validate before storing
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(body)
        tmp.replace(path)
        out["fetched"] += 1
        out["empty"] += not body
    return out
