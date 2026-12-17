"""Rule-only SMC backtest and matched baselines, net of costs (roadmap P2.5; PLAN §5, smc-spec §5, §7).

SYNTHETIC-FIRST HARNESS: every function takes its data as arguments (candidates, bars, optional S5,
cost model). Nothing here reads `data/`; only `main()` (the CLI for the post-G1 real run) loads files.

Arms, all evaluated through the same P2.4 labeller (`labels.barrier.label_candidates`), so costs,
entry timing (t+1 executable open), tie rules and R definition are identical across arms:
  real          every candidate is a trade at its own SL/TP (rule-only SMC)
  random_entry  K placebo entries per real candidate: same direction, same SL/TP distances (pips from
                the entry reference), same tf and horizon, at a random bar of the same killzone label
                and the same UTC calendar month, outside +-`exclude_bars` of every real decision bar
  placebo_zone  the same setup context (anchored at the real S3 bar) but the zone is random: same
                height, distance from price drawn from the real candidates' distance distribution
                (same tf and direction); entry mirrors the S4 rule of labels/setups.py (executable-side
                touch, close not through the far edge, allowed killzone, within W2 bars). SL/TP keep the
                real pip distances from the entry reference. News/rollover gates are NOT mirrored.

Exclusions before any metric (counted, in this order): `warmup`, null t0/t1, `censored`,
`entry_beyond_barrier`. Metrics are per trade in R net of spread, slippage and commission.
Consistency: the engine (`backtest.engine.run_backtest`) replays the same candidates; its time exits
fill at the NEXT bar open (an order submitted on bar iv fills on iv+1), the label exits at bar iv's
close, so they agree exactly only without an open/close gap (see `check_label_engine`).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl

from tcn_alpha.backtest.broker import Order
from tcn_alpha.backtest.engine import run_backtest
from tcn_alpha.labels.barrier import label_candidates
from tcn_alpha.smc.sessions import KILLZONES

EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
NY_TZ = "America/New_York"
UTC_US = pl.Datetime("us", "UTC")
CAND_REQUIRED = ("candidate_id", "known_at", "tf", "direction", "entry_ref", "sl", "tp")


@dataclass(frozen=True)
class BaselineConfig:
    """Every field is a trial parameter (logged via `as_dict`)."""

    horizon: int  # vertical barrier in entry-TF bars (same for real and placebos)
    k_draws: int = 200  # placebo draws per real candidate
    seed: int = 0
    exclude_bars: int = 12  # random entries avoid +-this many bars around any real decision bar
    w2_bars: int = 24  # placebo-zone S4 window; set to SetupParams.W2 of the candidates
    allowed_killzones: tuple[str, ...] | None = None  # None: the killzones present on the real candidates
    units: float = 100_000.0
    pip: float = 1e-4
    test_span: dt.timedelta = dt.timedelta(days=90)  # per-fold window (walk_forward_folds)
    n_boot: int = 1000  # SPA bootstrap draws

    def __post_init__(self) -> None:
        if self.horizon < 1 or self.k_draws < 1 or self.exclude_bars < 0 or self.w2_bars < 1:
            raise ValueError("horizon, k_draws, w2_bars >= 1 and exclude_bars >= 0 are required")
        if self.units <= 0 or self.pip <= 0 or self.test_span <= dt.timedelta(0) or self.n_boot < 2:
            raise ValueError("units, pip, test_span > 0 and n_boot >= 2 are required")

    def as_dict(self) -> dict:
        kz = None if self.allowed_killzones is None else list(self.allowed_killzones)
        return {**self.__dict__, "allowed_killzones": kz, "test_span": self.test_span.total_seconds() / 86400.0}


def killzone_labels(ts: pl.Series) -> pl.Series:
    """Killzone name (smc.sessions.KILLZONES, NY wall-clock minute, half-open) at each instant, else "none".

    Same convention as the sessions detector evaluated at a bar's ts_close, so a bar's label equals the
    `killzone` a candidate generated on that bar carries."""
    local = ts.dt.convert_time_zone(NY_TZ)
    minute = local.dt.hour().cast(pl.Int32) * 60 + local.dt.minute().cast(pl.Int32)
    expr = pl.lit("none")
    for name, (a, b) in KILLZONES.items():
        expr = pl.when((pl.col("m") >= a) & (pl.col("m") < b)).then(pl.lit(name)).otherwise(expr)
    return pl.DataFrame({"m": minute}).select(expr.alias("kz"))["kz"]


def _bars_for(bars: pl.DataFrame | Mapping[str, pl.DataFrame], tf: str) -> pl.DataFrame:
    return (bars if isinstance(bars, pl.DataFrame) else bars[tf]).sort("ts_close")


def check_candidates(cands: pl.DataFrame) -> None:
    missing = [c for c in CAND_REQUIRED if c not in cands.columns]
    if missing:
        raise ValueError(f"candidates missing {missing}")
    if cands["candidate_id"].n_unique() != cands.height:
        raise ValueError("candidate_id must be unique")


def label_set(cands: pl.DataFrame, bars, s5: pl.DataFrame | None, cfg: BaselineConfig, costs=None) -> pl.DataFrame:
    """The one labelling call used for every arm (identical horizon, costs, units, pip)."""
    return label_candidates(cands, bars, s5, horizon=cfg.horizon, costs=costs, units=cfg.units, pip=cfg.pip)


def split_usable(labelled: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
    """Rows eligible for metrics/CV and the exclusion counts. Reasons are exclusive, applied in order:
    warmup, null_t0_t1, censored, entry_beyond_barrier."""
    cols = set(labelled.columns)
    steps = [
        ("warmup", pl.col("warmup").fill_null(False) if "warmup" in cols else pl.lit(False)),
        ("null_t0_t1", pl.col("t0").is_null() | pl.col("t1").is_null()),
        ("censored", pl.col("censored")),
        ("entry_beyond_barrier", pl.col("exit_reason") == "entry_beyond_barrier"),
    ]
    counts: dict[str, int] = {}
    rest = labelled
    for name, bad in steps:
        counts[name] = rest.filter(bad).height
        rest = rest.filter(~bad)
    if rest["ret_R"].null_count():
        raise AssertionError("usable rows must have ret_R")
    return rest, counts
