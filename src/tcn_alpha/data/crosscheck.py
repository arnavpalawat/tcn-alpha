"""Cross-source check: our OANDA M1 mid closes vs an independent source's M1 mid closes.

Both inputs: frames with `ts_close` (UTC, bar close label) and `mid_c`. The reference is
QA-only (Dukascopy / HistData, downloaded by hand); it never feeds training.
Different venues quote slightly different prices, so we look at the distribution of the
difference and at days where it is unusually large, not at exact equality.
"""

from __future__ import annotations

import datetime as dt
import random

import polars as pl

LARGE_DIFF_PIPS = 3.0


def compare(ours: pl.DataFrame, ref: pl.DataFrame, pip: float) -> tuple[dict, pl.DataFrame]:
    a = ours.select("ts_close", pl.col("mid_c").alias("ours"))
    b = ref.select("ts_close", pl.col("mid_c").alias("ref"))
    j = a.join(b, on="ts_close", how="inner").with_columns(((pl.col("ours") - pl.col("ref")) / pip).alias("diff_pips"))
    summary = {
        "ours_minutes": a.height,
        "ref_minutes": b.height,
        "matched_minutes": j.height,
        "coverage_of_ref": round(j.height / b.height, 4) if b.height else None,
        "median_diff_pips": j["diff_pips"].median(),
        "mean_abs_diff_pips": j["diff_pips"].abs().mean(),
        "p99_abs_diff_pips": j["diff_pips"].abs().quantile(0.99),
        "share_over_threshold": round(float((j["diff_pips"].abs() > LARGE_DIFF_PIPS).mean()), 5) if j.height else None,
    }
    per_day = (
        j.group_by(pl.col("ts_close").dt.date().alias("date"))
        .agg(pl.len().alias("minutes"), pl.col("diff_pips").abs().mean().alias("mean_abs_diff"),
             (pl.col("diff_pips").abs() > LARGE_DIFF_PIPS).sum().alias("minutes_over_threshold"))
        .sort("mean_abs_diff", descending=True)
    )
    return summary, per_day


def best_shift(ours: pl.DataFrame, ref: pl.DataFrame, pip: float, shifts=range(-5, 6)) -> tuple[int, dict[int, float]]:
    """Minute shift of `ref` that best matches `ours` (mean |diff|). Aligned clocks give 0."""
    scores = {}
    for s in shifts:
        shifted = ref.with_columns(pl.col("ts_close").dt.offset_by(f"{s}m"))
        summary, _ = compare(ours, shifted, pip)
        scores[s] = summary["mean_abs_diff_pips"]
    valid = {k: v for k, v in scores.items() if v is not None}
    return min(valid, key=valid.get), scores


def sample_weeks(years: range, until: dt.date, seed: int = 20261217) -> list[dt.date]:
    """One Monday per year, chosen by a fixed seed (reproducible, not cherry-picked).
    Only weeks fully closed before `until` and clear of the Christmas holidays qualify."""
    rng = random.Random(seed)
    out = []
    for y in years:
        mondays = [d for d in (dt.date(y, 1, 1) + dt.timedelta(days=i) for i in range(366))
                   if d.year == y and d.weekday() == 0 and d + dt.timedelta(days=4) < dt.date(y, 12, 24)
                   and d + dt.timedelta(days=5) <= until]
        if mondays:
            out.append(rng.choice(mondays))
    return out
