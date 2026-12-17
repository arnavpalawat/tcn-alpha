"""News v1: fixed schedule of major recurring events (NFP, CPI, FOMC, ECB).

Source of truth: `news_events.csv` next to this module, one row per release, every row
citing the official page it came from. `time_source` says where the time came from:
`official` (stated on that page or an official schedule notice), `market` (no official time;
measured from the price reaction in our own S5 data, see `pick_time`), or `convention` (neither
available; the period's documented convention, user decision d-3ff8). Weakest last. Times are local to the publisher (`tz`), converted
with zoneinfo, so DST is handled per date.

Causality: scheduled events are published months ahead, so "minutes to next event" may use
them. Unscheduled events (emergency cuts) are only knowable afterwards: they feed
"minutes since last event" and never "minutes to next event".
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl

EVENTS_CSV = Path(__file__).with_name("news_events.csv")
COLUMNS = ["event", "date", "time_local", "tz", "scheduled", "time_source", "source_url"]
VALID_TZ = {"America/New_York", "Europe/Berlin"}
TIME_SOURCES = ("official", "market", "convention")


def load_events(path: Path = EVENTS_CSV) -> pl.DataFrame:
    """Validated events with `ts` (UTC). Raises on any malformed row rather than skipping it."""
    raw = pl.read_csv(path, schema_overrides={c: pl.String for c in COLUMNS})
    missing = set(COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    bad = raw.filter(
        pl.any_horizontal(pl.col(COLUMNS).is_null())
        | ~pl.col("tz").is_in(list(VALID_TZ))
        | ~pl.col("scheduled").is_in(["true", "false"])
        | ~pl.col("time_source").is_in(list(TIME_SOURCES))
        | ~pl.col("time_local").str.contains(r"^\d{2}:\d{2}$")
        | ~pl.col("source_url").str.starts_with("https://")
    )
    if bad.height:
        raise ValueError(f"{path.name}: {bad.height} invalid rows, first: {bad.row(0)}")
    naive = (pl.col("date") + " " + pl.col("time_local")).str.to_datetime("%Y-%m-%d %H:%M", time_unit="us")
    frames = [
        raw.filter(pl.col("tz") == tz).with_columns(
            naive.dt.replace_time_zone(tz, ambiguous="raise", non_existent="raise").dt.convert_time_zone("UTC").alias("ts")
        )
        for tz in sorted(raw["tz"].unique())
    ]
    ev = (pl.concat(frames) if frames else raw.with_columns(pl.lit(None, pl.Datetime("us", "UTC")).alias("ts")))
    ev = ev.with_columns((pl.col("scheduled") == "true").alias("scheduled")).select(
        "ts", "event", "scheduled", "date", "time_local", "tz", "time_source", "source_url"
    ).sort("ts")
    dupes = ev.filter(ev.select("event", "ts").is_duplicated())
    if dupes.height:
        raise ValueError(f"{path.name}: duplicate events {dupes.select('event', 'ts').rows()[:3]}")
    return ev


def features(ts: pl.Series, events: pl.DataFrame, blackout_before_min: int = 15, blackout_after_min: int = 30) -> pl.DataFrame:
    """Per timestamp (e.g. bar ts_close): minutes to next scheduled event, minutes since last event
    (any), their names, and a symmetric-parameter blackout flag. Windows are placeholders until
    calibrated from our own spreads (spec §3)."""
    left = pl.DataFrame({"ts": ts}).with_row_index("_i").sort("ts")
    sched = events.filter("scheduled").select(pl.col("ts").alias("next_ts"), pl.col("event").alias("next_event"))
    past = events.select(pl.col("ts").alias("last_ts"), pl.col("event").alias("last_event"))
    out = (
        left.join_asof(sched, left_on="ts", right_on="next_ts", strategy="forward")
        .join_asof(past, left_on="ts", right_on="last_ts", strategy="backward")
        .with_columns(
            ((pl.col("next_ts") - pl.col("ts")).dt.total_seconds() / 60).alias("min_to_next_event"),
            ((pl.col("ts") - pl.col("last_ts")).dt.total_seconds() / 60).alias("min_since_event"),
        )
        .with_columns(
            ((pl.col("min_to_next_event") <= blackout_before_min) | (pl.col("min_since_event") <= blackout_after_min))
            .fill_null(False).alias("in_blackout")
        )
        .sort("_i")
    )
    return out.select("ts", "min_to_next_event", "next_event", "min_since_event", "last_event", "in_blackout")


def event_response(s5: pl.DataFrame, ts: list, after_s: int = 120, before_s: int = 1800) -> pl.DataFrame:
    """QA for event times: mid-price activity (sum of |S5 mid change| in pips-agnostic price units)
    in the `after_s` seconds from each candidate time, divided by the per-second rate in the
    `before_s` seconds before it. A real release shows a large ratio exactly at its time."""
    mid = s5.sort("ts").select("ts", ((pl.col("bid_c") + pl.col("ask_c")) / 2).diff().abs().alias("move"))
    rows = []
    for t in ts:
        post = mid.filter((pl.col("ts") >= t) & (pl.col("ts") < t + dt.timedelta(seconds=after_s)))["move"].sum()
        pre = mid.filter((pl.col("ts") >= t - dt.timedelta(seconds=before_s)) & (pl.col("ts") < t))["move"].sum()
        pre_rate = pre / before_s
        rows.append({"ts": t, "post": post, "pre": pre, "ratio": (post / after_s) / pre_rate if pre_rate else None})
    return pl.DataFrame(rows, schema={"ts": pl.Datetime("us", "UTC"), "post": pl.Float64, "pre": pl.Float64, "ratio": pl.Float64})


def pick_time(s5: pl.DataFrame, date: str, candidates: list[str], tz: str = "America/New_York",
              min_ratio: float = 5.0, dominance: float = 3.0) -> tuple[str | None, dict[str, float | None]]:
    """Choose the release time among `candidates` (local HH:MM) from the market reaction.
    Returns (time or None, ratio per candidate). None = ambiguous: never guess, ask a human."""
    local = [dt.datetime.fromisoformat(f"{date}T{c}") for c in candidates]
    ts = (pl.Series(local).dt.replace_time_zone(tz).dt.convert_time_zone("UTC").cast(pl.Datetime("us", "UTC")))
    r = event_response(s5, ts.to_list())
    ratios = dict(zip(candidates, r["ratio"].to_list()))
    ranked = sorted(((v, k) for k, v in ratios.items() if v is not None), reverse=True)
    if not ranked or ranked[0][0] < min_ratio:
        return None, ratios
    if len(ranked) > 1 and ranked[0][0] < dominance * max(ranked[1][0], 1e-12):
        return None, ratios
    return ranked[0][1], ratios
