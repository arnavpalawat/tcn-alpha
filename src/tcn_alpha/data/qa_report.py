"""Year-by-year QA run -> data/qa/<INSTRUMENT>.md plus parquet of every flagged item for review."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl

from tcn_alpha.data import candles, qa


def analysable_years(years: list[int], instrument: str) -> tuple[list[int], list[int]]:
    """Split requested years into (allowed, sealed). Sealed-holdout years (d-cd2c) are never analysed
    before Gate 4. Years before splits.SPLIT.dev_start.year are excluded from `allowed` (no data exists
    there, and the guard would refuse them). Allowed years are passed through splits.guard as a second
    lock, per segment: EURUSD guards the development part ("development") and the validation part
    ("validation") separately, other instruments guard the whole span as "pretrain". Each segment is a
    closed range ending just before its end, so the sealed start is never touched."""
    from tcn_alpha.data import splits

    sp = splits.SPLIT
    allowed = [y for y in years if sp.dev_start.year <= y < sp.sealed_start.year]
    if allowed:
        utc = dt.timezone.utc
        if instrument in splits.EVALUATION_INSTRUMENTS:
            segments = [("development", sp.dev_start, sp.dev_end), ("validation", sp.val_start, sp.val_end)]
        else:
            segments = [("pretrain", sp.dev_start, sp.sealed_start)]
        for purpose, lo, hi in segments:
            ys = [y for y in allowed if lo <= dt.datetime(y, 1, 1, tzinfo=utc) < hi]
            if ys:
                start = dt.datetime(min(ys), 1, 1, tzinfo=utc)
                end = min(hi, dt.datetime(max(ys) + 1, 1, 1, tzinfo=utc)) - dt.timedelta(microseconds=1)
                splits.guard((start, end), purpose, instrument=instrument)
    return allowed, [y for y in years if y >= sp.sealed_start.year]


def run(root: Path, instrument: str, years: list[int], granularity: str = "S5") -> pl.DataFrame:
    summary, all_gaps, all_spikes, all_days, profiles, lags = [], [], [], [], [], []
    years, sealed = analysable_years(years, instrument)
    for year in years:
        lo, hi = dt.date(year, 1, 1), dt.date(year + 1, 1, 1)
        s5 = candles.load(root, instrument, granularity, lo, hi)
        if s5.height == 0:
            continue
        p = qa.prepare(s5, instrument)
        g, s = qa.gaps(p), qa.spikes(p)
        d = qa.daily_counts(p, dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc),
                            dt.datetime(year + 1, 1, 1, tzinfo=dt.timezone.utc))
        lag = qa.dst_lag(p)
        on = p.filter(~pl.col("off_session"))
        summary.append({
            "year": year, "candles": p.height, "off_session": int(p["off_session"].sum()),
            "bad_ohlc": int(p["bad_ohlc"].sum()), "crossed": int(p["crossed"].sum()),
            "zero_spread": int((on["spread_pips"] <= 0).sum()),
            "gaps_30m": g.height, "gap_hours": round(g["minutes"].sum() / 60, 1) if g.height else 0.0,
            "spikes": s.height, "trading_days": d.height, "thin_days": int(d["low"].sum()),
            "spread_median": on["spread_pips"].median(), "spread_p99": on["spread_pips"].quantile(0.99),
            "dst_lag": lag["lag_minutes"].item(), "dst_ok": lag["ok"].item(),
        })
        all_gaps.append(g.with_columns(pl.lit(year).alias("year")))
        all_spikes.append(s.with_columns(pl.lit(year).alias("year")))
        all_days.append(d.with_columns(pl.lit(year).alias("year")))
        profiles.append(qa.spread_profile(p).with_columns(pl.lit(year).alias("year")))
    out = root / "qa"
    out.mkdir(parents=True, exist_ok=True)
    summ = pl.DataFrame(summary)
    for name, frames in (("gaps", all_gaps), ("spikes", all_spikes), ("days", all_days), ("spread_profile", profiles)):
        if frames:
            pl.concat(frames).write_parquet(out / f"{instrument}_{granularity}_{name}.parquet")
    note = f"\n\nSealed holdout years not analysed (d-cd2c, opened only after Gate 4): {sealed}\n" if sealed else ""
    (out / f"{instrument}_{granularity}.md").write_text(render(instrument, granularity, summ, all_gaps, all_spikes) + note)
    return summ


def _table(df: pl.DataFrame) -> str:
    if df.height == 0:
        return "_none_\n"
    cols = df.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if v is None else str(v) for v in row) + " |" for row in df.rows()]
    return "\n".join(lines) + "\n"


def render(instrument: str, granularity: str, summ: pl.DataFrame, gaps: list, spikes: list) -> str:
    g = pl.concat(gaps).sort("minutes", descending=True).head(15) if gaps else pl.DataFrame()
    s = pl.concat(spikes).sort("dev_pips", descending=True).head(15) if spikes else pl.DataFrame()
    bad_dst = summ.filter(pl.col("dst_ok") == False)["year"].to_list() if summ.height else []  # noqa: E712
    return (
        f"# Data QA — {instrument} {granularity} (OANDA bid/ask)\n\n"
        f"Generated {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC. Items are flagged for review, never deleted.\n"
        f"Thresholds: gaps > {qa.GAP_MINUTES} min in session; spikes > max({qa.SPIKE_MIN_PIPS} pips, "
        f"{qa.SPIKE_SPREAD_MULT}× local median spread) from a 21-candle median; thin day < "
        f"{qa.LOW_DAY_FRACTION:.0%} of the year's median candle count. Spreads in pips.\n\n"
        f"**DST self-test:** expected lag -60 min. Failing years: {bad_dst or 'none'}.\n\n"
        f"## By year\n\n{_table(summ)}\n## Longest gaps\n\n{_table(g)}\n## Largest spikes\n\n{_table(s)}"
    )


def news_check(root: Path, instrument: str, granularity: str = "S5", weak_ratio: float = 1.5) -> pl.DataFrame:
    """Market reaction at every listed event time. Real releases show a jump in activity at
    their time; events with ratio < weak_ratio are listed for human review (possible wrong
    date/time, or simply a non-event). Nothing is changed automatically."""
    from tcn_alpha.data import news

    from tcn_alpha.data import splits

    ev = news.load_events().filter(pl.col("ts") < splits.SPLIT.sealed_start)  # never the sealed holdout
    rows = []
    for year in sorted(ev["ts"].dt.year().unique().to_list()):
        s5 = candles.load(root, instrument, granularity, dt.date(year, 1, 1), dt.date(year + 1, 1, 1))
        if s5.height == 0:
            continue
        ey = ev.filter(pl.col("ts").dt.year() == year)
        r = news.event_response(s5, ey["ts"].to_list())
        rows.append(ey.select("ts", "event", "scheduled", "time_source").with_columns(r["ratio"]))
    out = pl.concat(rows) if rows else pl.DataFrame()
    if out.height:
        summ = out.group_by("event").agg(
            pl.len().alias("events"), pl.col("ratio").median().round(1).alias("median_ratio"),
            (pl.col("ratio") < weak_ratio).sum().alias("weak"), pl.col("ratio").is_null().sum().alias("no_data"),
        ).sort("event")
        weak = out.filter(pl.col("ratio") < weak_ratio).sort("ratio")
        qa_dir = root / "qa"
        qa_dir.mkdir(parents=True, exist_ok=True)
        out.write_parquet(qa_dir / f"news_{instrument}_reaction.parquet")
        (qa_dir / f"news_{instrument}.md").write_text(
            f"# News schedule check — {instrument} reaction at listed times\n\n"
            f"ratio = activity in the 2 min after the listed time ÷ rate in the 30 min before. "
            f"Weak (< {weak_ratio}) rows are for review, not deletion.\n\n## By event\n\n{_table(summ)}\n"
            f"## Weakest reactions\n\n{_table(weak.head(40))}"
        )
    return out
