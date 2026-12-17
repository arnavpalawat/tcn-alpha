"""Broker interface shared by the simulator (P2.2) and the live OANDA adapter (L.2).

Strategy code only ever talks to a `Broker`; the simulator and the live adapter implement the same
Protocol, so there is one code path from backtest to live (docs/PLAN.md §3).

Semantics every implementation must honor
- Time is UTC, tz-aware. Bars are labeled by close time `ts_close`. A strategy sees bar t only after t
  closed; an order submitted while handling bar t can fill no earlier than bar t+1.
- Side is +1 (buy / long) or -1 (sell / short). Buys fill on the ask, sells on the bid, plus adverse
  slippage. Stop-loss / take-profit of a long are tested on the bid; of a short, on the ask.
- Each submitted order becomes its own position (hedging model, no netting). Exits are driven by the
  position's attached sl/tp or by `close_position`.
- Prices are absolute price levels (e.g. 1.08500), sizes are base-currency `units`.
- `Fill` is emitted for every entry and every exit; `ts` is the best-known execution time.
- Ids are strings. `Order.id` is assigned by the broker on `submit` (the returned order carries it);
  a live adapter maps it to the venue id via `client_tag`/`venue_id`.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

BUY, SELL = 1, -1
OrderType = Literal["market", "limit", "stop"]
FillReason = Literal["entry", "stop_loss", "take_profit", "close", "end_of_data"]


@dataclass(frozen=True)
class Order:
    """A request. `price` is required for limit/stop and ignored for market. `id`/`ts` are filled in by
    the broker (`ts` = time of submission, i.e. the close of the bar being handled)."""

    side: int
    units: float
    type: OrderType = "market"
    price: float | None = None
    sl: float | None = None
    tp: float | None = None
    close_position_id: str | None = None  # market order that closes this position (side/units implied)
    tag: str = ""  # free-form strategy label, copied to the ledger
    id: str = ""
    ts: dt.datetime | None = None

    def validate(self) -> None:
        if self.close_position_id is not None:
            if self.type != "market":
                raise ValueError("close orders must be market orders")
            return
        if self.side not in (BUY, SELL):
            raise ValueError("side must be +1 or -1")
        if not self.units > 0:
            raise ValueError("units must be positive")
        if self.type not in ("market", "limit", "stop"):
            raise ValueError(f"unknown order type {self.type!r}")
        if self.type != "market" and (self.price is None or not self.price > 0):
            raise ValueError(f"{self.type} order needs a positive price")
        if self.sl is not None and self.tp is not None and (self.tp - self.sl) * self.side <= 0:
            raise ValueError("sl and tp are on the wrong sides of each other for this side")


@dataclass(frozen=True)
class Fill:
    id: str
    order_id: str
    position_id: str
    ts: dt.datetime  # execution time (S5 candle open when resolved intra-bar, else bar open/close)
    bar_ts_close: dt.datetime  # close of the bar during which the fill happened
    side: int  # side of the fill itself (an exit of a long is a sell: -1)
    units: float
    price: float  # executable price including slippage
    reason: FillReason
    slippage: float  # adverse price units included in `price`
    commission: float  # account currency
    tie_rule: str = "none"  # how a same-bar SL/TP conflict was decided (exits only)


@dataclass(frozen=True)
class Position:
    id: str
    order_id: str
    side: int
    units: float
    entry_price: float
    entry_ts: dt.datetime
    sl: float | None
    tp: float | None
    tag: str = ""


@dataclass(frozen=True)
class Account:
    balance: float  # realized, net of commission
    equity: float  # balance + unrealized, marked on the executable (liquidation) side
    unrealized_pnl: float
    open_positions: int
    currency: str = "USD"


FillCallback = Callable[[Fill], None]


@runtime_checkable
class Broker(Protocol):
    def submit(self, order: Order) -> Order:
        """Accept an order; return it with `id` and `ts` set. Never fills before the next bar."""

    def cancel(self, order_id: str) -> bool:
        """Cancel a pending order. False if unknown or already filled."""

    def pending_orders(self) -> list[Order]: ...

    def positions(self) -> list[Position]: ...

    def account(self) -> Account: ...

    def close_position(self, position_id: str) -> Order:
        """Submit a market order closing the position (fills on the next bar)."""

    def on_bar(self, bar: Mapping) -> list[Fill]:
        """Advance to a CLOSED bar: process pending orders and exits, mark equity, return fills."""

    def on_fill(self, callback: FillCallback) -> None:
        """Register a callback invoked synchronously for every fill."""
