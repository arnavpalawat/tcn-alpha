"""Cross-source check: our OANDA M1 mid closes vs an independent source's M1 mid closes.

Both inputs: frames with `ts_close` (UTC, bar close label) and `mid_c`. The reference is
QA-only (Dukascopy / HistData, downloaded by hand); it never feeds training.
Different venues quote slightly different prices, so we look at the distribution of the
difference and at days where it is unusually large, not at exact equality.
"""

from __future__ import annotations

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
