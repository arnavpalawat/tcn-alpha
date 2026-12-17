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
- divergence, after >= 30 live trades: mean R below the backtest's 5th percentile for that sample size, or
  average adverse slippage > 2x the backtest assumption -> KILLED.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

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
