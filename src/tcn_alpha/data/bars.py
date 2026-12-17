"""Bars layer: S5 bid/ask candles -> M1, M5, M15, H1, H4, D, W bars (docs/smc-spec.md §1).

data/bars/oanda/<INSTRUMENT>/<TF>/<YYYY>.parquet   bars with ts_close in [YYYY-01-01, YYYY+1-01-01) UTC
(file year = ts_close.year, so no development/validation file ever holds a sealed-year bar;
splits._file_year must agree)

Conventions
- Every bar is labeled by its CLOSE time `ts_close` (exclusive end, UTC). `ts_open` is informational.
  Invariant: every source candle ends at or before its bar's ts_close (no bar contains its future).
- M1..H1: UTC buckets (they align with the 17:00 NY day, which always falls on a UTC hour).
  H4, D, W: New York clock, FX day 17:00 -> 17:00, H4 opens at 17/21/01/05/09/13 NY.
- Bars hold IN-SESSION data only (D5: week = Sun 17:00 -> Fri 17:00 NY). OANDA also quotes before the
  Sunday open and at the Friday 17:00 close; those indicative quotes (median spread ~6 pips vs 0.9 in
  session, 2010) stay in raw/candles and are counted by QA, but never enter any bar or HTF high/low.
- Trading date = NY date of (ts + 7h); Saturday/Sunday trading dates roll to Monday (only reachable
  for in-session data at the exact boundary, kept for safety).
  Week = ISO week of the trading date, closing Friday 17:00 NY.
- mid_h/mid_l use max/min of (bid_h+ask_h)/2 per S5 candle: an approximation, since bid and ask
  extremes need not coincide. Geometry uses mid; executable tests use bid/ask (spec §1).
- Spreads are in price units. Bars only exist where candles exist: gaps are never filled.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl

from tcn_alpha.data import candles

NY = "America/New_York"
UTC_TF = {"M1": "1m", "M5": "5m", "M15": "15m", "H1": "1h"}
TIMEFRAMES = [*UTC_TF, "H4", "D", "W"]
S5 = dt.timedelta(seconds=5)
MARGIN = dt.timedelta(days=10)


def _ny_to_utc(naive_local: pl.Expr, ambiguous: str = "raise") -> pl.Expr:
    """17:00/05:00/09:00/13:00/21:00 NY are never ambiguous. 01:00 NY is, on fall-back Sunday: the H4
    bar 21:00->01:00 closes, and the 01:00->05:00 bar opens, at the FIRST 01:00 (EDT), so the later
    bar spans both 01:00 hours. Callers pass ambiguous="earliest" for those 01:00 boundaries."""
    return naive_local.dt.replace_time_zone(NY, ambiguous=ambiguous, non_existent="raise").dt.convert_time_zone("UTC")


def bucket(df: pl.DataFrame, tf: str) -> pl.DataFrame:
    """Add ts_open/ts_close bucket bounds (UTC) for timeframe tf."""
    if tf in UTC_TF:
        every = UTC_TF[tf]
        return df.with_columns(pl.col("ts").dt.truncate(every).alias("ts_open")).with_columns(
            pl.col("ts_open").dt.offset_by(every).alias("ts_close")
        )
    local = pl.col("ts").dt.convert_time_zone(NY).dt.replace_time_zone(None)
    shifted = local + pl.duration(hours=7)  # trading day starts at 00:00 in shifted time
    if tf == "H4":
        start = shifted.dt.truncate("4h")
        return df.with_columns(
            _ny_to_utc(start - pl.duration(hours=7), "earliest").alias("ts_open"),
            _ny_to_utc(start - pl.duration(hours=3), "earliest").alias("ts_close"),
        )
    tdate = shifted.dt.date()
    wd = tdate.dt.weekday()  # Mon=1 .. Sun=7
    tdate = pl.when(wd >= 6).then(tdate.dt.offset_by("1d") + pl.duration(days=7 - wd)).otherwise(tdate)
    if tf == "D":
        close_day = tdate
        open_day = tdate.dt.offset_by("-1d")
    elif tf == "W":
        close_day = tdate.dt.offset_by("4d") - pl.duration(days=tdate.dt.weekday() - 1)  # Friday
        open_day = close_day.dt.offset_by("-5d")  # Sunday
    else:
        raise ValueError(tf)
    at17 = lambda d: d.cast(pl.Datetime("us")) + pl.duration(hours=17)  # noqa: E731
    return df.with_columns(_ny_to_utc(at17(open_day)).alias("ts_open"), _ny_to_utc(at17(close_day)).alias("ts_close"))


def off_session_expr(ts: pl.Expr = pl.col("ts")) -> pl.Expr:
    """True outside the FX week (D5): trading-day weekday of NY time + 7h is Saturday or Sunday."""
    return (ts.dt.convert_time_zone(NY).dt.replace_time_zone(None) + pl.duration(hours=7)).dt.weekday() >= 6


def make_bars(s5: pl.DataFrame, tf: str) -> pl.DataFrame:
    s5 = s5.filter(~off_session_expr()).sort("ts").with_columns(
        ((pl.col("bid_h") + pl.col("ask_h")) / 2).alias("_mid_h"),
        ((pl.col("bid_l") + pl.col("ask_l")) / 2).alias("_mid_l"),
        (pl.col("ask_o") - pl.col("bid_o")).alias("_spr_o"),
        (pl.col("ask_c") - pl.col("bid_c")).alias("_spr_c"),
    )
    b = bucket(s5, tf)
    out = b.group_by("ts_close", maintain_order=True).agg(
        pl.col("ts_open").first(),
        *[pl.col(f"{s}_o").first() for s in ("bid", "ask")],
        *[pl.col(f"{s}_h").max() for s in ("bid", "ask")],
        *[pl.col(f"{s}_l").min() for s in ("bid", "ask")],
        *[pl.col(f"{s}_c").last() for s in ("bid", "ask")],
        pl.col("_mid_h").max().alias("mid_h"),
        pl.col("_mid_l").min().alias("mid_l"),
        pl.col("_spr_o").first().alias("spread_o"),
        pl.col("_spr_c").last().alias("spread_c"),
        pl.col("_spr_c").mean().alias("spread_mean"),
        pl.max_horizontal(pl.col("_spr_o").max(), pl.col("_spr_c").max()).alias("spread_max"),
        pl.col("volume").sum(),
        pl.len().alias("n_s5"),
        (pl.col("bad_ohlc") | pl.col("crossed")).any().alias("has_flagged"),
        pl.col("ts").max().alias("_last_ts"),
    )
    if out.height and (out["_last_ts"] + S5 > out["ts_close"]).any():
        raise AssertionError(f"{tf}: a bar contains data after its close label")
    return (
        out.with_columns(
            ((pl.col("bid_o") + pl.col("ask_o")) / 2).alias("mid_o"),
            ((pl.col("bid_c") + pl.col("ask_c")) / 2).alias("mid_c"),
        )
        .drop("_last_ts")
        .select(
            "ts_close", "ts_open", "mid_o", "mid_h", "mid_l", "mid_c",
            *[f"{s}_{k}" for s in ("bid", "ask") for k in "ohlc"],
            "spread_o", "spread_c", "spread_mean", "spread_max", "volume", "n_s5", "has_flagged",
        )
        .sort("ts_close")
    )


def bars_path(root: Path, instrument: str, tf: str, year: int) -> Path:
    return root / "bars" / "oanda" / instrument / tf / f"{year:04d}.parquet"


def build_year(root: Path, instrument: str, year: int, granularity: str = "S5") -> dict[str, int]:
    """Build every timeframe for bars closing in `year`; margins keep edge bars whole."""
    lo, hi = dt.date(year, 1, 1), dt.date(year + 1, 1, 1)
    s5 = candles.load(root, instrument, granularity, lo - MARGIN, hi + MARGIN)
    lo_ts = dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc)
    hi_ts = dt.datetime(year + 1, 1, 1, tzinfo=dt.timezone.utc)
    counts = {}
    for tf in TIMEFRAMES:
        bars = make_bars(s5, tf).filter((pl.col("ts_close") >= lo_ts) & (pl.col("ts_close") < hi_ts))
        path = bars_path(root, instrument, tf, year)
        path.parent.mkdir(parents=True, exist_ok=True)
        bars.write_parquet(path)
        counts[tf] = bars.height
    return counts
