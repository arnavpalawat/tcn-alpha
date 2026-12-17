"""P2.1 cost model: expected spread by time of day, slippage, commission, break-even maths.

IMPORTANT, what this is and is not
- The backtester fills against the ACTUAL bid/ask in the data, so the spread is already paid there.
  `CostModel.spread()` is the EXPECTED full spread from the dev-years time-of-day profile. It is for
  planning and gating (break-even win rate, scalping cost gate, FVG sizing) and as a stand-in at
  times where bar data is missing. Do not add it on top of bid/ask fills (that double-counts).
- `slippage()` is the extra adverse move on top of the quoted price. It is NOT measured: every
  default below is an ASSUMPTION to be calibrated against real fills in practice (Gate 6).

Units: `spread()` and `slippage()` return PRICE units (EURUSD 0.0001 = 1 pip). Everything named
`*_pips` is in pips. The pip size is per instrument (EURUSD 0.0001, USDJPY 0.01) via qa.pip_size.

Causality: the profile is time-of-day only (DST regime + UTC minute), built from development years
(splits.guard in spreads.build_profile). Scheduled news is knowable in advance and may open a window
before the release; unscheduled events only open windows after (same rule as data.news.features).
"""

from __future__ import annotations

import bisect
import datetime as dt
import zoneinfo
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from tcn_alpha.data import news, qa, spreads

UTC = dt.timezone.utc
NY = zoneinfo.ZoneInfo("America/New_York")
LONDON = zoneinfo.ZoneInfo("Europe/London")
KINDS = ("market", "stop", "limit")
_HOUR = dt.timedelta(hours=1)


@dataclass(frozen=True)
class SlippageParams:
    """All ASSUMPTIONS, to be calibrated against real OANDA fills (Gate 6). Not measured."""

    base_pips: float = 0.1            # market-order slippage in normal liquid conditions
    stop_mult: float = 2.0            # stop orders fill through the level in a moving market
    rollover_mult: float = 5.0        # thin book around 17:00 NY
    news_mult: float = 3.0            # high-impact release windows
    off_session_mult: float = 2.0     # outside liquid hours and on weekends
    rollover_before_min: int = 5      # window around 17:00 NY: [-before, +after]
    rollover_after_min: int = 15
    news_before_min: int = 15         # matches news.features defaults (placeholders there too)
    news_after_min: int = 30
    liquid_hours_ny: tuple[int, int] = (3, 16)  # [start, end) NY hour; London open to NY afternoon
    limit_fill_prob: float = 1.0      # optimistic default; set < 1 to model missed limit fills


def breakeven_winrate(cost_pips: float, stop_pips: float, rr: float = 1.0) -> float:
    """Win rate at which expectancy is zero. Win pays rr*s - c, loss costs s + c, so
    p = (s + c) / ((1 + rr) * s); at rr=1 this is 0.5 + c/(2s) (spec §7: c=0.6, s=5 -> 0.56)."""
    if stop_pips <= 0 or rr <= 0 or cost_pips < 0:
        raise ValueError("need stop_pips > 0, rr > 0, cost_pips >= 0")
    return (stop_pips + cost_pips) / ((1 + rr) * stop_pips)


@dataclass(frozen=True)
class GateResult:
    passed: bool
    ratio: float            # expected move / cost
    expected_move_pips: float
    cost_pips: float
    min_ratio: float


def scalping_cost_gate(expected_move_pips: float, cost_pips: float, min_ratio: float = 2.0) -> GateResult:
    """Cost gate for WP S.1 (PLAN tension 1): the expected gross move per window must beat the
    round-trip cost by `min_ratio`. min_ratio=2.0 is an ASSUMED safety margin, not a derived value
    (ratio 1.0 is pure break-even before any variance or slippage surprise)."""
    if cost_pips <= 0:
        raise ValueError("cost_pips must be > 0")
    ratio = expected_move_pips / cost_pips
    return GateResult(ratio >= min_ratio, ratio, expected_move_pips, cost_pips, min_ratio)


def _as_utc(ts: dt.datetime) -> dt.datetime:
    if ts.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware")
    return ts.astimezone(UTC)


def _regime(ts: dt.datetime) -> str:
    """Same definition as qa.prepare: US DST = NY offset -4h, EU DST = London offset +1h."""
    us = ts.astimezone(NY).utcoffset() == -4 * _HOUR
    eu = ts.astimezone(LONDON).utcoffset() == _HOUR
    return "summer" if us and eu else "winter" if not us and not eu else "mixed"


class CostModel:
    def __init__(self, profile: pl.DataFrame, instrument: str = "EUR_USD", *, stat: str = "median",
                 events: pl.DataFrame | None = None, slippage_params: SlippageParams | None = None,
                 commission_per_million: float = 0.0, reference_units: float = 100_000.0):
        missing = {"regime", "utc_minute", stat} - set(profile.columns)
        if missing:
            raise ValueError(f"profile missing columns {sorted(missing)}")
        if profile.height == 0:
            raise ValueError("empty spread profile")
        self.instrument = instrument
        self.pip = qa.pip_size(instrument)
        self.params = slippage_params or SlippageParams()
        self.commission_per_million = commission_per_million
        self.reference_units = reference_units
        rows = profile.select("regime", "utc_minute", stat).drop_nulls().iter_rows()
        self._pips: dict[tuple[str, int], float] = {(r, int(m)): float(v) for r, m, v in rows}
        if not self._pips:
            raise ValueError("spread profile has no values")
        self._by_minute: dict[int, float] = {}
        for (_, m), v in self._pips.items():
            self._by_minute[m] = max(v, self._by_minute.get(m, v))
        self._global_max = max(self._pips.values())
        self._news_ts, self._news_sched = self._index_events(events)

    @classmethod
    def from_profile(cls, profile: pl.DataFrame, instrument: str = "EUR_USD", **kw) -> CostModel:
        return cls(profile, instrument, **kw)

    @classmethod
    def from_data_root(cls, root: Path, instrument: str = "EUR_USD", events: pl.DataFrame | None = None,
                       **kw) -> CostModel:
        """Load the stored dev-years profile (spreads.load_profile defaults to dev_start..dev_end,
        so no validation/sealed data is involved). Events default to the shipped news schedule."""
        return cls(spreads.load_profile(root, instrument), instrument,
                   events=news.load_events() if events is None else events, **kw)

    @staticmethod
    def _index_events(events: pl.DataFrame | None) -> tuple[list[dt.datetime], list[bool]]:
        if events is None or events.height == 0:
            return [], []
        ev = events.sort("ts")
        return ev["ts"].to_list(), ev["scheduled"].to_list()

    # ---- spread -------------------------------------------------------------------------------

    def spread_pips(self, ts: dt.datetime) -> float:
        """Expected full spread in pips. A (regime, minute) absent from the profile falls back
        conservatively to the WIDEST value at that minute in any regime, else the profile-wide max."""
        t = _as_utc(ts)
        minute = t.hour * 60 + t.minute
        v = self._pips.get((_regime(t), minute))
        if v is None:
            v = self._by_minute.get(minute, self._global_max)
        return v

    def spread(self, ts: dt.datetime) -> float:
        """Expected FULL spread in price units. Planning/gating only; see module docstring."""
        return self.spread_pips(ts) * self.pip

    # ---- slippage -----------------------------------------------------------------------------

    def in_rollover(self, ts: dt.datetime) -> bool:
        ny = _as_utc(ts).astimezone(NY)
        mins = ny.hour * 60 + ny.minute - 17 * 60
        return -self.params.rollover_before_min <= mins <= self.params.rollover_after_min

    def in_news_window(self, ts: dt.datetime) -> bool:
        t = _as_utc(ts)
        i = bisect.bisect_right(self._news_ts, t)
        if i:  # last event at or before t: any event opens the after-window
            if t - self._news_ts[i - 1] <= dt.timedelta(minutes=self.params.news_after_min):
                return True
        # next scheduled event at/after t opens the before-window (unscheduled never known ahead)
        for j in range(i, len(self._news_ts)):
            if self._news_ts[j] - t > dt.timedelta(minutes=self.params.news_before_min):
                break
            if self._news_sched[j]:
                return True
        return False

    def is_off_session(self, ts: dt.datetime) -> bool:
        ny = _as_utc(ts).astimezone(NY)
        # same weekend definition as bars.off_session_expr: trading day (NY + 7h) is Sat/Sun
        if (ny + dt.timedelta(hours=7)).isoweekday() >= 6:
            return True
        lo, hi = self.params.liquid_hours_ny
        return not lo <= ny.hour < hi

    def slippage(self, ts: dt.datetime, side: int, kind: str) -> float:
        """Adverse price units for one fill, always >= 0: apply as fill = quote + side * slippage
        (buy pays more, sell receives less). Limit orders get 0."""
        if side not in (1, -1):
            raise ValueError("side must be +1 (buy) or -1 (sell)")
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if kind == "limit":
            return 0.0
        p = self.params
        pips = p.base_pips * (p.stop_mult if kind == "stop" else 1.0)
        for active, mult in ((self.in_rollover(ts), p.rollover_mult), (self.in_news_window(ts), p.news_mult),
                             (self.is_off_session(ts), p.off_session_mult)):
            if active:
                pips *= mult
        return pips * self.pip

    def fill_probability(self, ts: dt.datetime, kind: str) -> float:
        """Optional hook: chance a resting order fills when price touches it. 1.0 except limits,
        which use params.limit_fill_prob (ASSUMPTION; 1.0 is optimistic). Backtester may ignore it."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        return self.params.limit_fill_prob if kind == "limit" else 1.0

    # ---- commission and break-even ------------------------------------------------------------

    def commission(self, units: float) -> float:
        """Account-currency cost of ONE fill. OANDA spread-only accounts: 0 by default."""
        return abs(units) * self.commission_per_million / 1_000_000

    def commission_pips(self) -> float:
        """Round-trip (2 fills) commission in pips at `reference_units`, assuming the account
        currency is the quote currency (pip value = units * pip size)."""
        return 2 * self.commission(self.reference_units) / (self.reference_units * self.pip)

    def round_trip_pips(self, ts: dt.datetime) -> float:
        """Spread + 2 * market slippage + commission-equivalent, in pips, for break-even maths."""
        slip = 2 * self.slippage(ts, 1, "market") / self.pip
        return self.spread_pips(ts) + slip + self.commission_pips()
