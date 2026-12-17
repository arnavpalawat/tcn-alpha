"""P2.3 setup generator S0 -> S4 (docs/smc-spec.md §5) plus named-composite evaluation slices.

Long side described; short is the exact mirror. Every stage is stamped at its own `known_at` and the candidate
is emitted at S4.known_at (the decision bar close). Nothing after that bar is read (truncation test).

  S0  HTF structure state == bull (feature `htf_{htf}_{htf_scale}_state`, completed HTF bars only), read at S1.
      s0_at = the bar at which that state last changed to bull.
  S1  SSL breach (the sweep detector's `sweep_breach` event, at the breach bar). d-87cd: the resolved class
      (wick_sweep / failed_breakout / held) is a delayed target and is NEVER read; `s1_close_back=True` instead
      requires the breach bar itself to have closed back above the level (known at the breach bar).
      Level-group split / significance filter (integrator note m-5e39): `s1_groups`, `s1_swing_scales`,
      `s1_min_pen_atr`. Placebo levels never qualify.
  S2  structure event on `scale`: CHoCH_bull, or BOS_bull with displacement (`disp_aligned`), 1..W1 bars after S1.
      The latest pending S1 is the parent; every pending S1 of that side is consumed.
  S3  zone from the S2 impulse, resolved `s3_wait_bars` after S2 (an FVG is known one bar after its middle
      candle): the OB whose break is the S2 event (d-9892) and/or the latest bull FVG whose middle candle lies in
      (S1, S2] and is not yet filled. Both and overlapping -> "ob+fvg" with the intersection as zone (the unicorn
      proxy; breakers were dropped, d-309d). Both but disjoint -> `zone_pref`.
  S4  within W2 bars of S3 (strictly after it): the bar's executable-side wick enters the zone (long: ask_l <=
      top, d-e3d1), its mid close has not gone through the far edge (d-0702), the close is inside an allowed
      killzone (d-c493), not in a news blackout, not in rollover. A touch outside those windows does not consume
      the setup; it keeps waiting until W2.
  SL  beyond the S1 sweep extreme (lowest mid low S1..S2) and/or the zone far edge (`sl_mode`), minus a buffer.
  TP  nearest opposing registry/EQ level that is unswept at S4 and known at S4 (`tp_groups`).
  entry_ref = mid close at S4 (geometry on mid; executable prices belong to the label step, d-e3d1).

Warm-up: rows whose S4 falls inside the first `warmup_days` of the input are flagged `warmup` (HTF features need
months of history). `drop_warmup=True` removes them instead.
Slices are EVALUATION ONLY, never features. They are pure functions of information known at S4.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from typing import Any

import polars as pl

from tcn_alpha.smc.sessions import SessionFeatures
from tcn_alpha.smc.suite import DETECTORS, SuiteResult, run_suite

KZ_NAMES = ("asia", "london", "ny_am", "london_close", "ny_pm")
DROP_REASONS = ("sl_wrong_side", "tp_no_level", "tp_wrong_side", "rr_nonpositive", "rr_below_min")


@dataclass(frozen=True)
class SetupParams:
    """Every field is a tunable trial parameter; `as_dict()` is JSON-safe and feeds `log_trial(params=...)`."""

    scale: str = "int"  # structure scale for S2 (and the OB scale; suite OB runs on "int")
    W1: int = 12  # S2 within W1 entry-TF bars of S1
    W2: int = 24  # S4 within W2 bars of S3
    s3_wait_bars: int = 1  # bars after S2 before the zone is fixed (late FVG completion)
    htf: str = "H1"
    htf_scale: str = "int"
    s1_groups: tuple[str, ...] | None = None  # None = every non-placebo group
    s1_swing_scales: tuple[str, ...] = ("ext",)  # swing-group sweeps: only these swing scales qualify
    s1_min_pen_atr: float = 0.0  # significance: penetration (ATR[t-1] units) at the breach bar
    s1_close_back: bool = False  # require the breach bar to close back inside (known at the breach bar)
    allow_bos: bool = True  # S2 may be BOS with displacement as well as CHoCH
    use_ob: bool = True
    use_fvg: bool = True
    zone_pref: str = "ob"  # when OB and FVG are both present but disjoint
    killzones: tuple[str, ...] = ("london", "ny_am", "london_close", "ny_pm")
    block_news: bool = True
    block_rollover: bool = True
    sl_mode: str = "widest"  # "sweep" | "zone" | "widest"
    sl_buffer_pips: float = 1.0
    tp_groups: tuple[str, ...] | None = None  # None = every non-placebo group
    min_rr: float = 0.0
    warmup_days: float = 90.0
    drop_warmup: bool = False
    crt_htf: str = "H1"  # HTF whose candles define the CRT slice
    pip: float = 0.0001

    def __post_init__(self) -> None:
        if self.W1 < 1 or self.W2 < 1 or self.s3_wait_bars < 0:
            raise ValueError("W1, W2 >= 1 and s3_wait_bars >= 0")
        if self.sl_mode not in ("sweep", "zone", "widest") or self.zone_pref not in ("ob", "fvg"):
            raise ValueError("bad sl_mode / zone_pref")
        if not (self.use_ob or self.use_fvg):
            raise ValueError("need use_ob or use_fvg")
        bad = set(self.killzones) - set(KZ_NAMES)
        if bad or self.scale not in ("int", "ext"):
            raise ValueError(f"bad killzones {bad} or scale {self.scale!r}")

    def as_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(dataclasses.asdict(self)))

    def trial_key(self) -> str:
        return hashlib.sha1(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()[:12]


@dataclass
class SetupResult:
    candidates: pl.DataFrame
    drops: Counter  # sl/tp invalid candidates, by reason (DROP_REASONS)
    funnel: Counter  # stage pass/fail counts, incl. `s1:{group}` and `s1_rejected:{why}`
    params: SetupParams

    def __post_init__(self) -> None:
        self.drops, self.funnel = Counter(self.drops), Counter(self.funnel)


def run_inputs(bars: pl.DataFrame, tf: str, news_events: pl.DataFrame | None = None) -> SuiteResult:
    """Run all 11 detectors (sessions with the optional point-in-time news calendar). One code path with live."""
    names = [n for n in DETECTORS if n != "sessions"]
    res = run_suite(bars, tf, names)
    from tcn_alpha.smc.core import run_detector  # local: keeps the module header focused on the contract

    sess = run_detector(SessionFeatures(tf, news_events), bars)
    feats = res.features.join(sess.features, on="ts_close", how="left", maintain_order="left")
    return SuiteResult(res.events, res.state_updates, feats, res.seconds)
