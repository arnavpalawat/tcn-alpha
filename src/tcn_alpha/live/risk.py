"""L.2 risk layer: position sizing and kill rules from the user's decisions (Q3 d-d6ed, Q4 d-fb6c).

Pure and broker-agnostic, so the backtest engine and live trading apply the SAME gate (no trade that would be
impossible or forbidden live may appear in a backtest).

Sizing (Q3): quarter-Kelly from closed-trade R multiples, f* = mean(R) / mean(R^2) (continuous Kelly for
log-growth with outcomes expressed as multiples of the amount risked), capped at 1% of equity.
Until the estimate is RELIABLE (>= 100 closed trades AND the 95% lower bound of mean R > 0): fixed 0.5%, or lower
if quarter-Kelly (computed once >= 30 trades exist) says lower. A non-positive estimated edge gives 0 risk:
trading stops with reason `non_positive_edge_estimate` and a human decides (no invented minimum size).

Kill rules (Q4):
- drawdown >= 10% from the equity peak -> KILLED (flatten; only `reenable` by a human clears it).
- realized loss <= -2R within one FX day (17:00 NY -> 17:00 NY) -> no new entries until the next FX day.
- exposure: at most 1 open position per instrument, 2 in total; never an entry while that instrument has one
  (US account: FIFO + no hedging, d-d6ed).
- feed health not ok (live/feed.FeedHealth) -> no new entries while unhealthy.
- news blackout (data/news.features(...)["in_blackout"] for the decision time) -> no new entries. Window sizes
  are news.features placeholders until calibrated from the spread profile.
- divergence, after >= 30 live trades: mean R below the backtest's 5th percentile for that sample size, or
  average adverse slippage > 2x the backtest assumption -> KILLED.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
Z95 = 1.959963984540054


@dataclass(frozen=True)
class RiskConfig:
    fixed_risk: float = 0.005
    kelly_fraction: float = 0.25
    risk_cap: float = 0.01
    kelly_min_trades: int = 100
    kelly_early_trades: int = 30
    max_drawdown: float = 0.10
    daily_loss_R: float = 2.0
    max_per_instrument: int = 1
    max_total: int = 2
    divergence_min_trades: int = 30
    slippage_ratio_limit: float = 2.0
    leverage: float = 50.0  # US majors (d-d6ed)


@dataclass(frozen=True)
class BacktestBaseline:
    """What live is compared against: 5th percentile of mean R over samples of the live size, and the
    slippage (pips) the backtest cost model assumed."""

    mean_R_p5: float
    assumed_slippage_pips: float


def kelly(r: Sequence[float]) -> float:
    """Full continuous Kelly fraction of equity to risk per trade, >= 0."""
    if not r:
        return 0.0
    m = sum(r) / len(r)
    m2 = sum(x * x for x in r) / len(r)
    return max(0.0, m / m2) if m2 > 0 else 0.0


def edge_lower_bound(r: Sequence[float]) -> float:
    """95% lower confidence bound of mean R (normal approximation)."""
    n = len(r)
    if n < 2:
        return -math.inf
    m = sum(r) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in r) / (n - 1))
    return m - Z95 * sd / math.sqrt(n)


@dataclass(frozen=True)
class Sizing:
    risk: float  # fraction of equity lost if the stop is hit
    mode: str  # "fixed" | "kelly_lowered" | "kelly" | "non_positive_edge_estimate"


def risk_fraction(closed_R: Sequence[float], cfg: RiskConfig = RiskConfig()) -> Sizing:
    n = len(closed_R)
    qk = cfg.kelly_fraction * kelly(closed_R) if n >= cfg.kelly_early_trades else None
    if n >= cfg.kelly_min_trades and edge_lower_bound(closed_R) > 0:
        return Sizing(min(cfg.risk_cap, qk), "kelly")
    if qk is not None and qk <= 0:
        return Sizing(0.0, "non_positive_edge_estimate")
    if qk is not None and qk < cfg.fixed_risk:
        return Sizing(qk, "kelly_lowered")
    return Sizing(cfg.fixed_risk, "fixed")


def units_for_risk(equity: float, risk: float, entry: float, stop: float, instrument: str,
                   cfg: RiskConfig = RiskConfig(), max_total: int | None = None) -> int:
    """Units so that hitting `stop` loses `risk` x equity (USD account), floored to whole units and capped so the
    position's notional stays within leverage x equity / max_total. Quote-USD pairs (EUR_USD) lose |entry-stop|
    USD per unit; USD-base pairs (USD_JPY) lose |entry-stop| JPY = |entry-stop|/price USD per unit."""
    dist = abs(entry - stop)
    if dist <= 0 or risk <= 0 or equity <= 0:
        return 0
    base, quote = instrument.split("_")
    if quote == "USD":
        loss_per_unit, notional_per_unit = dist, entry
    elif base == "USD":
        loss_per_unit, notional_per_unit = dist / entry, 1.0
    else:
        raise ValueError(f"{instrument}: cross pairs need a conversion rate (not supported)")
    units = equity * risk / loss_per_unit
    cap = cfg.leverage * equity / (max_total or cfg.max_total) / notional_per_unit
    return int(math.floor(min(units, cap) + 1e-6))  # tolerance: 50/0.0020000000000000018 must give 25000, not 24999


def fx_day(ts: dt.datetime) -> dt.date:
    """FX trading date: 17:00 New York starts the next day (d-dc39)."""
    return (ts.astimezone(NY).replace(tzinfo=None) + dt.timedelta(hours=7)).date()


@dataclass(frozen=True)
class Decision:
    allowed: bool
    units: int = 0
    risk: float = 0.0
    sizing_mode: str = ""
    reasons: tuple[str, ...] = ()


@dataclass
class RiskManager:
    equity: float
    cfg: RiskConfig = field(default_factory=RiskConfig)
    baseline: BacktestBaseline | None = None
    closed_R: list[float] = field(default_factory=list)  # every closed trade, for sizing
    live_R: list[float] = field(default_factory=list)  # live trades only, for divergence
    killed: str | None = None
    _peak: float = 0.0
    _day: dt.date | None = None
    _day_R: float = 0.0
    _slippage: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._peak = self.equity

    # ------------------------------------------------------------------ inputs
    def update_equity(self, equity: float) -> None:
        self.equity = equity
        self._peak = max(self._peak, equity)
        if self.drawdown >= self.cfg.max_drawdown and not self.killed:
            self.killed = f"max_drawdown {self.drawdown:.1%} >= {self.cfg.max_drawdown:.0%}"

    def record_close(self, r_multiple: float, ts: dt.datetime, live: bool = True) -> None:
        self.closed_R.append(r_multiple)
        if live:
            self.live_R.append(r_multiple)
        day = fx_day(ts)
        if day != self._day:
            self._day, self._day_R = day, 0.0
        self._day_R += r_multiple
        self._check_divergence()

    def record_slippage(self, adverse_pips: float) -> None:
        self._slippage.append(adverse_pips)
        self._check_divergence()

    def kill(self, reason: str) -> None:
        self.killed = self.killed or reason

    def reenable(self, confirmation: str) -> None:
        """Human-only: clears a kill and restarts drawdown measurement from current equity.
        Requires the literal confirmation so code paths cannot re-enable trading by accident."""
        if confirmation != "I have reviewed the kill reason":
            raise PermissionError("reenable needs explicit human confirmation")
        self.killed, self._peak = None, self.equity

    # ------------------------------------------------------------------ derived
    @property
    def drawdown(self) -> float:
        return 0.0 if self._peak <= 0 else max(0.0, 1 - self.equity / self._peak)

    def _check_divergence(self) -> None:
        b = self.baseline
        if b is None or self.killed:
            return
        n = len(self.live_R)
        if n >= self.cfg.divergence_min_trades and sum(self.live_R) / n < b.mean_R_p5:
            self.killed = f"divergence: live mean R {sum(self.live_R) / n:.2f} < backtest p5 {b.mean_R_p5:.2f} after {n} trades"
        if len(self._slippage) >= self.cfg.divergence_min_trades and b.assumed_slippage_pips > 0:
            avg = sum(self._slippage) / len(self._slippage)
            if avg > self.cfg.slippage_ratio_limit * b.assumed_slippage_pips:
                self.killed = f"divergence: slippage {avg:.2f} pips > {self.cfg.slippage_ratio_limit:g}x assumed {b.assumed_slippage_pips:.2f}"

    # ------------------------------------------------------------------ the gate
    def check_entry(self, instrument: str, entry: float, stop: float, now: dt.datetime,
                    open_by_instrument: Mapping[str, int], health=None, in_news_blackout: bool = False) -> Decision:
        reasons = []
        if self.killed:
            reasons.append(f"killed: {self.killed}")
        if self._day == fx_day(now) and self._day_R <= -self.cfg.daily_loss_R:
            reasons.append(f"daily_loss {self._day_R:.2f}R <= -{self.cfg.daily_loss_R:g}R")
        if open_by_instrument.get(instrument, 0) >= self.cfg.max_per_instrument:
            reasons.append(f"exposure: {instrument} already has an open position (FIFO/no hedging)")
        if sum(open_by_instrument.values()) >= self.cfg.max_total:
            reasons.append(f"exposure: {self.cfg.max_total} positions open")
        if in_news_blackout:
            reasons.append("news_blackout")
        if health is not None and not health.ok:
            reasons.append("feed: " + ",".join(health.reasons))
        sizing = risk_fraction(self.closed_R, self.cfg)
        if sizing.risk <= 0:
            reasons.append(sizing.mode)
        units = units_for_risk(self.equity, sizing.risk, entry, stop, instrument, self.cfg) if not reasons else 0
        if not reasons and units < 1:
            reasons.append("size_below_one_unit")
        return Decision(not reasons, units, sizing.risk, sizing.mode, tuple(reasons))
