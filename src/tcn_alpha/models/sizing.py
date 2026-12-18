"""P4.5 sizing: calibrated probability -> risk fraction per row, reusing live.risk (user decision d-d6ed).

Rule per row:
  expected R = p_cal * rr - (1 - p_cal) * 1, using the PLANNED reward:risk `rr` (known at decision time from the
  structural SL/TP). The realised ret_R / label are never used (they are the outcome). Loss is 1R by definition.
  risk = 0 if abstain, p_cal null, or expected R <= 0.
  Otherwise risk = min(base, kelly_fraction * f_row) where
    base  = live.risk.risk_fraction(closed_R).risk  (0.5% fixed until RELIABLE = >=100 closed trades and 95%
            lower bound of mean R > 0; then quarter-Kelly of the closed-trade history, hard-capped at 1%),
    f_row = mean(R)/mean(R^2) for the row's two-point R distribution (same f* as live.risk.kelly, closed form).
  Taking the min means a thin edge under p_cal can lower the risk below base but never raise it above the
  live reliability gate.
"""

from __future__ import annotations

from typing import Sequence

import polars as pl

from tcn_alpha.live.risk import RiskConfig, risk_fraction


def size(frame: pl.DataFrame, *, rr: float | str, closed_R: Sequence[float] = (),
         cfg: RiskConfig = RiskConfig()) -> pl.DataFrame:
    """Adds exp_R and risk. `rr` is a constant planned reward:risk or the name of a planned-rr column."""
    rr_e = pl.col(rr) if isinstance(rr, str) else pl.lit(float(rr))
    base = risk_fraction(list(closed_R), cfg).risk
    p = pl.col("p_cal")
    f = frame.with_columns(rr_e.alias("_rr")).with_columns((p * pl.col("_rr") - (1 - p)).alias("exp_R"))
    m2 = p * pl.col("_rr") ** 2 + (1 - p)
    f_row = pl.col("exp_R") / m2
    ok = (~pl.col("abstain")) & p.is_not_null() & (pl.col("exp_R") > 0)
    risk = pl.when(ok).then(pl.min_horizontal(pl.lit(base), cfg.kelly_fraction * f_row)).otherwise(0.0)
    return f.with_columns(risk.alias("risk")).drop("_rr")
