"""Decoded layer: raw day documents -> typed bid/ask candles in monthly parquet.

data/candles/oanda/<INSTRUMENT>/<GRAN>/<YYYY-MM>.parquet
data/candles/oanda/<INSTRUMENT>/<GRAN>/<YYYY-MM>.sources.json  (raw sha256 per day)

Columns (one row per OANDA candle; `ts` is the candle OPEN time, UTC):
  ts, bid_o, bid_h, bid_l, bid_c, ask_o, ask_h, ask_l, ask_c, volume (quote updates),
  bad_ohlc (high/low inconsistent with open/close), crossed (ask < bid at open or close)
Rows are flagged, never dropped or repaired here. Incomplete candles and candles
outside their request window are excluded (they are not observations of that window).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import polars as pl

from tcn_alpha.data import raw

PRICE_COLS = [f"{side}_{k}" for side in ("bid", "ask") for k in "ohlc"]
SCHEMA = {"ts": pl.Datetime("us", "UTC"), **{c: pl.Float64 for c in PRICE_COLS}, "volume": pl.Int64}


def decode_day(doc: dict) -> pl.DataFrame:
    rows: dict[str, list] = {k: [] for k in ["epoch", *PRICE_COLS, "volume"]}
    for w in doc["windows"]:
        for c in json.loads(w["body"]).get("candles", []):
            t = float(c["time"])
            if not c.get("complete", False) or not (w["from"] <= t < w["to"]):
                continue
            rows["epoch"].append(int(round(t * 1_000_000)))
            for side in ("bid", "ask"):
                for k in "ohlc":
                    rows[f"{side}_{k}"].append(float(c[side][k]))
            rows["volume"].append(int(c["volume"]))
    df = pl.DataFrame(rows, schema={"epoch": pl.Int64, **{c: pl.Float64 for c in PRICE_COLS}, "volume": pl.Int64})
    df = (
        df.with_columns(pl.from_epoch("epoch", time_unit="us").dt.replace_time_zone("UTC").alias("ts"))
        .drop("epoch")
        .unique(subset="ts", keep="first", maintain_order=True)
        .sort("ts")
        .select(list(SCHEMA))
    )
    return with_flags(df)


def with_flags(df: pl.DataFrame) -> pl.DataFrame:
    bad = pl.lit(False)
    for side in ("bid", "ask"):
        o, h, l, c = (pl.col(f"{side}_{k}") for k in "ohlc")
        bad = bad | (h < pl.max_horizontal(o, c)) | (l > pl.min_horizontal(o, c)) | (l <= 0)
    crossed = (pl.col("ask_o") < pl.col("bid_o")) | (pl.col("ask_c") < pl.col("bid_c"))
    return df.with_columns(bad.alias("bad_ohlc"), crossed.alias("crossed"))


def month_paths(root: Path, instrument: str, granularity: str, year: int, month: int) -> tuple[Path, Path]:
    d = root / "candles" / "oanda" / instrument / granularity
    stem = f"{year:04d}-{month:02d}"
    return d / f"{stem}.parquet", d / f"{stem}.sources.json"


def build_month(root: Path, instrument: str, granularity: str, year: int, month: int) -> tuple[pl.DataFrame, dict]:
    """Rebuild one month from raw. Missing raw days are listed, not invented."""
    first = dt.date(year, month, 1)
    nxt = dt.date(year + month // 12, month % 12 + 1, 1)
    frames, sources, missing = [], {}, []
    for day in raw.iter_days(first, nxt):
        doc = raw.read_day(root, instrument, granularity, day)
        if doc is None:
            missing.append(day.isoformat())
            continue
        _, meta_path = raw.day_paths(root, instrument, granularity, day)
        sources[day.isoformat()] = json.loads(meta_path.read_text())["sha256"]
        frames.append(decode_day(doc))
    df = pl.concat(frames) if frames else with_flags(pl.DataFrame(schema=SCHEMA))
    manifest = {"instrument": instrument, "granularity": granularity, "month": first.strftime("%Y-%m"),
                "rows": df.height, "raw_sha256": sources, "missing_raw_days": missing}
    out, side = month_paths(root, instrument, granularity, year, month)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    side.write_text(json.dumps(manifest, indent=1))
    return df, manifest


def load(root: Path, instrument: str, granularity: str, start: dt.date, end: dt.date) -> pl.DataFrame:
    """Candles with ts in [start, end), read from monthly parquet files."""
    files = []
    y, m = start.year, start.month
    while dt.date(y, m, 1) < end:
        path, _ = month_paths(root, instrument, granularity, y, m)
        if path.exists():
            files.append(path)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    if not files:
        return with_flags(pl.DataFrame(schema=SCHEMA))
    lo = dt.datetime(start.year, start.month, start.day, tzinfo=dt.timezone.utc)
    hi = dt.datetime(end.year, end.month, end.day, tzinfo=dt.timezone.utc)
    return pl.read_parquet(files).filter((pl.col("ts") >= lo) & (pl.col("ts") < hi)).sort("ts")
