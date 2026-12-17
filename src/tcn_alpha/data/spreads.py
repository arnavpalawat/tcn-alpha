"""P0.6 spread profile: OANDA bid/ask spread by UTC minute of day and DST regime (spec §7, exp. 3).

Consumers: FVG minimum size (q × median spread at that time of day), session/news blackout
calibration, and the P2.1 cost model.

- Built from S5 candles (close spread), in-session only, in pips (0.01 for JPY pairs).
- Regime = "summer" (US and EU on DST), "winter" (neither), "mixed" (the 2-3 weeks a year
  when only the US has switched). Same definition as qa.prepare.
- Quantiles are exact: OANDA spreads move in 0.1-pip steps, so we count each spread value per
  (regime, minute) and read quantiles off cumulative counts.
- The range is checked with splits.guard: by default DEVELOPMENT years only (2010-2021), so the
  profile never sees validation or sealed data. NOTE (look-ahead within dev): a profile over all
  dev years lets a 2010 feature know typical 2021 spreads. Spreads narrowed over time, so this is
  small but real; pass an expanding [start, end) per year when a feature must be strictly causal.

data/spreads/<INSTRUMENT>_<start>_<end>.parquet: regime, utc_minute, n, mean, median, p90, p99
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl

from tcn_alpha.data import candles, qa, splits

QUANTILES = {"median": 0.5, "p90": 0.9, "p99": 0.99}


def _purpose(instrument: str) -> str:
    return "development" if instrument in splits.EVALUATION_INSTRUMENTS else "pretrain"


def profile_path(root: Path, instrument: str, start: dt.datetime, end: dt.datetime) -> Path:
    return root / "spreads" / f"{instrument}_{start:%Y%m%d}_{end:%Y%m%d}.parquet"


def counts(s5: pl.DataFrame, instrument: str) -> pl.DataFrame:
    """Histogram rows: regime, utc_minute, spread_pips (0.1-pip bins), n. In-session candles only."""
    p = qa.prepare(s5, instrument)
    return (
        p.filter(~pl.col("off_session"))
        .with_columns(pl.col("spread_pips").round(1))
        .group_by("regime", "utc_minute", "spread_pips")
        .agg(pl.len().cast(pl.Int64).alias("n"))
    )


def from_counts(hist: pl.DataFrame) -> pl.DataFrame:
    """Exact quantiles per (regime, utc_minute) from summed histogram counts."""
    h = (
        hist.group_by("regime", "utc_minute", "spread_pips").agg(pl.col("n").sum())
        .sort("regime", "utc_minute", "spread_pips")
        .with_columns(
            pl.col("n").cum_sum().over("regime", "utc_minute").alias("cum"),
            pl.col("n").sum().over("regime", "utc_minute").alias("total"),
        )
    )
    stats = [
        pl.col("spread_pips").filter(pl.col("cum") >= q * pl.col("total")).first().alias(name)
        for name, q in QUANTILES.items()
    ]
    return (
        h.group_by("regime", "utc_minute")
        .agg(pl.col("n").sum(), ((pl.col("spread_pips") * pl.col("n")).sum() / pl.col("n").sum()).round(3).alias("mean"), *stats)
        .sort("regime", "utc_minute")
    )


def build_profile(root: Path, instrument: str, start: dt.datetime = splits.SPLIT.dev_start,
                  end: dt.datetime = splits.SPLIT.dev_end, granularity: str = "S5") -> pl.DataFrame:
    """Profile over candles with ts in [start, end), guarded against validation/sealed reads."""
    splits.guard((start, end - dt.timedelta(microseconds=1)), _purpose(instrument), instrument=instrument)
    hists = []
    for year in range(start.year, end.year + 1):
        lo = max(start.date(), dt.date(year, 1, 1))
        hi = min(end.date(), dt.date(year + 1, 1, 1))
        if lo >= hi:
            continue
        s5 = candles.load(root, instrument, granularity, lo, hi)
        if s5.height:
            hists.append(counts(s5, instrument))
    if not hists:
        raise ValueError(f"no {instrument} candles in [{start}, {end})")
    prof = from_counts(pl.concat(hists))
    path = profile_path(root, instrument, start, end)
    path.parent.mkdir(parents=True, exist_ok=True)
    prof.write_parquet(path)
    return prof


def load_profile(root: Path, instrument: str, start: dt.datetime = splits.SPLIT.dev_start,
                 end: dt.datetime = splits.SPLIT.dev_end) -> pl.DataFrame:
    return pl.read_parquet(profile_path(root, instrument, start, end))


def spread_at(ts: pl.Series, profile: pl.DataFrame, stat: str = "median") -> pl.Series:
    """Expected spread (pips) at each timestamp from its DST regime and UTC minute of day.
    Uses only the profile, never the bar's own spread, so it is safe as a live input."""
    frame = pl.DataFrame({"ts": ts}).with_row_index("_i")
    keyed = qa.prepare(
        frame.with_columns(*[pl.lit(1.0).alias(c) for c in ("bid_c", "ask_c")]), "EUR_USD"
    ).select("_i", "regime", "utc_minute")
    out = keyed.join(profile.select("regime", "utc_minute", stat), on=["regime", "utc_minute"], how="left").sort("_i")
    return out[stat].alias(f"spread_{stat}")
