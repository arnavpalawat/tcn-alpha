"""Data QA: completeness, validity, spikes, spread profile and a DST self-test.

Heuristic thresholds are reported alongside results; flagged items are for human
review, never auto-deleted. Spreads are in pips (0.01 for JPY pairs, else 0.0001).
"""

from __future__ import annotations

import polars as pl

from tcn_alpha.data import bars, candles

GAP_MINUTES = 30
SPIKE_MIN_PIPS = 5.0
SPIKE_SPREAD_MULT = 10.0
LOW_DAY_FRACTION = 0.25
I32 = pl.Int32


def pip_size(instrument: str) -> float:
    return 0.01 if instrument.endswith("JPY") else 0.0001


def prepare(s5: pl.DataFrame, instrument: str) -> pl.DataFrame:
    pip = pip_size(instrument)
    naive_utc = pl.col("ts").dt.replace_time_zone(None)
    ny = pl.col("ts").dt.convert_time_zone(bars.NY).dt.replace_time_zone(None)
    ldn = pl.col("ts").dt.convert_time_zone("Europe/London").dt.replace_time_zone(None)
    return s5.sort("ts").with_columns(
        ((pl.col("ask_c") - pl.col("bid_c")) / pip).round(2).alias("spread_pips"),
        ((pl.col("bid_c") + pl.col("ask_c")) / 2).alias("mid"),
        pl.lit(pip).alias("pip"),
        ny.alias("ny"),
        (ny + pl.duration(hours=7)).dt.weekday().alias("s_wd"),  # trading-day weekday, 6/7 = off-session
        ((ny - naive_utc).dt.total_hours() == -4).alias("us_dst"),
        ((ldn - naive_utc).dt.total_hours() == 1).alias("eu_dst"),
        (pl.col("ts").dt.hour().cast(I32) * 60 + pl.col("ts").dt.minute().cast(I32)).alias("utc_minute"),
        pl.col("ts").dt.year().alias("year"),
    ).with_columns(
        (pl.col("s_wd") >= 6).alias("off_session"),
        pl.when(pl.col("us_dst") & pl.col("eu_dst")).then(pl.lit("summer"))
        .when(~pl.col("us_dst") & ~pl.col("eu_dst")).then(pl.lit("winter"))
        .otherwise(pl.lit("mixed")).alias("regime"),
    )


def gaps(p: pl.DataFrame, minutes: int = GAP_MINUTES) -> pl.DataFrame:
    """In-session gaps longer than `minutes`. Excluded: weekend closures (spanning Saturday noon NY)
    and gaps touching an off-session quote (stray quotes after Friday close / before Sunday open)."""
    g = p.select(
        pl.col("ts").alias("gap_start"), pl.col("ts").shift(-1).alias("gap_end"),
        pl.col("ny").alias("ny_start"), pl.col("ny").shift(-1).alias("ny_end"),
        (pl.col("off_session") | pl.col("off_session").shift(-1)).alias("edge"),
    ).drop_nulls().filter(~pl.col("edge")).with_columns(((pl.col("gap_end") - pl.col("gap_start")).dt.total_minutes()).alias("minutes"))
    wd = pl.col("ny_start").dt.weekday().cast(I32)  # Mon=1..Sun=7
    sat_noon = pl.col("ny_start").dt.date().cast(pl.Datetime("us")) + pl.duration(days=(6 - wd) % 7, hours=12)
    sat_noon = pl.when(sat_noon <= pl.col("ny_start")).then(sat_noon + pl.duration(days=7)).otherwise(sat_noon)
    md = pl.col("ny_start").dt.strftime("%m-%d")
    return (
        g.filter(pl.col("minutes") > minutes)
        .with_columns((sat_noon < pl.col("ny_end")).alias("weekend"),
                      md.is_in(["12-24", "12-25", "12-26", "12-31", "01-01", "01-02"]).alias("holiday_window"))
        .filter(~pl.col("weekend"))
        .select("gap_start", "gap_end", "minutes", "holiday_window")
        .sort("minutes", descending=True)
    )


def spikes(p: pl.DataFrame) -> pl.DataFrame:
    """Mid prices far from their local median (centered window: QA only, never a feature)."""
    med = pl.col("mid").rolling_median(window_size=21, center=True)
    sp_med = pl.col("spread_pips").rolling_median(window_size=201, center=True)
    dev = ((pl.col("mid") - med).abs() / pl.col("pip")).round(1).alias("dev_pips")
    thresh = pl.max_horizontal(pl.lit(SPIKE_MIN_PIPS), SPIKE_SPREAD_MULT * sp_med).round(1)
    return (
        p.with_columns(dev, thresh.alias("threshold_pips"))
        .filter(pl.col("dev_pips") > pl.col("threshold_pips"))
        .select("ts", "mid", "dev_pips", "threshold_pips", "spread_pips")
        .sort("dev_pips", descending=True)
    )


def daily_counts(p: pl.DataFrame, start=None, end=None) -> pl.DataFrame:
    """S5 count per trading day; days cut by the [start, end) UTC range are dropped."""
    d = bars.make_bars(p.select(*candles.SCHEMA, "bad_ohlc", "crossed"), "D")
    if start is not None:
        d = d.filter(pl.col("ts_open") >= start)
    if end is not None:
        d = d.filter(pl.col("ts_close") <= end)
    med = d["n_s5"].median() or 0
    return d.select(pl.col("ts_close").dt.convert_time_zone(bars.NY).dt.date().alias("trading_date"), "n_s5").with_columns(
        (pl.col("n_s5") < LOW_DAY_FRACTION * med).alias("low")
    )


def spread_profile(p: pl.DataFrame) -> pl.DataFrame:
    return (
        p.filter(~pl.col("off_session") & (pl.col("regime") != "mixed"))
        .group_by("regime", (pl.col("utc_minute") // 60).alias("utc_hour"))
        .agg(pl.col("spread_pips").median().alias("median"), pl.col("spread_pips").quantile(0.9).alias("p90"),
             pl.col("spread_pips").quantile(0.99).alias("p99"), pl.len().alias("n"))
        .sort("regime", "utc_hour")
    )


def dst_lag(p: pl.DataFrame, max_lag: int = 180) -> pl.DataFrame:
    """Per year: shift (minutes) aligning summer's mean-spread-by-UTC-minute curve to winter's.
    Correct UTC timestamps on a NY-clock market give -60."""
    rows = []
    for year in sorted(p["year"].unique().to_list()):
        prof = {}
        for regime in ("summer", "winter"):
            s = (p.filter((pl.col("year") == year) & (pl.col("regime") == regime) & ~pl.col("off_session"))
                 .group_by("utc_minute").agg(pl.col("spread_pips").mean()))
            prof[regime] = dict(zip(s["utc_minute"].to_list(), s["spread_pips"].to_list()))
        if min(len(prof["summer"]), len(prof["winter"])) < 1000:
            rows.append({"year": year, "lag_minutes": None, "ok": None})
            continue
        best = max(range(-max_lag, max_lag + 1), key=lambda lag: _corr(prof["summer"], prof["winter"], lag))
        rows.append({"year": year, "lag_minutes": best, "ok": best == -60})
    return pl.DataFrame(rows, schema={"year": pl.Int32, "lag_minutes": pl.Int32, "ok": pl.Boolean})


def _corr(summer: dict, winter: dict, lag: int) -> float:
    pairs = [(v, winter[(m - lag) % 1440]) for m, v in summer.items() if (m - lag) % 1440 in winter]
    n = len(pairs)
    if n < 100:
        return float("-inf")
    mx = sum(a for a, _ in pairs) / n
    my = sum(b for _, b in pairs) / n
    cov = sum((a - mx) * (b - my) for a, b in pairs)
    vx = sum((a - mx) ** 2 for a, _ in pairs)
    vy = sum((b - my) ** 2 for _, b in pairs)
    return cov / (vx * vy) ** 0.5 if vx and vy else float("-inf")
