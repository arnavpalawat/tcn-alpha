"""Event-driven bid/ask simulator implementing `broker.Broker` (roadmap P2.2).

Timing: bars are processed in `ts_close` order. `SimBroker.on_bar(bar)` first resolves orders that
were pending BEFORE this bar (so an order submitted while handling bar t fills no earlier than bar t+1),
then SL/TP exits, then marks equity; only afterwards does the strategy see the bar.

Fills (docs/smc-spec.md §1, §7): buys on the ask, sells on the bid, plus adverse slippage from the cost
model. A long's SL is tested on the bid low and its TP on the bid high; a short mirrors this on the ask.
A level gapped through fills at the first available price (the open), not the level.

Intra-bar ordering uses S5 candles whose open time lies in [bar.ts_open, bar.ts_close) -- never anything
later. `tie_rule` on every exit records which rule decided:
  none                       not a barrier exit (market close / end of data)
  single_barrier             only one barrier was reachable in the bar
  s5_order                   both inside the bar, S5 order decided
  s5_same_candle_stop_first  both inside one S5 candle -> stop first (conservative)
  no_s5_stop_first           both inside the bar, no S5 candles for it -> stop first
  s5_incomplete_stop_first   bar hit both but S5 candles show neither -> stop first
Entry candle: a limit/stop entry fills at an unknown moment inside its candle (or bar, without S5), so
only the SL (never the TP) is honored in that same candle/bar.

Model: each order is its own position (no netting); account currency = quote currency, so
pnl = price difference * units. Costs: `cost_model` duck type (spread/slippage/commission/round_trip_pips),
default none. Fills use data bid/ask; `spread()` is not used here.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np
import polars as pl

from tcn_alpha import config
from tcn_alpha.backtest.broker import Account, Broker, Fill, FillCallback, Order, Position
from tcn_alpha.data import candles, splits

EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
_US = dt.timedelta(microseconds=1)
_PX = [f"{s}_{k}" for s in ("bid", "ask") for k in "ohlc"]
BARRIER_RULES = ("single_barrier", "s5_order", "s5_same_candle_stop_first", "no_s5_stop_first",
                 "s5_incomplete_stop_first")


class _NoCosts:
    def slippage(self, ts, side, kind) -> float:
        return 0.0

    def commission(self, units) -> float:
        return 0.0


@dataclass
class _Pos:
    pos: Position
    entry_commission: float
    entry_slippage: float
    entry_bar_close: dt.datetime
    partial: bool  # entered mid-bar at an unknown moment (limit/stop)
    start_idx: int | None  # S5 candle index of entry within the entry bar (None: unknown)


def _us(ts: dt.datetime) -> int:
    return (ts - EPOCH) // _US


class SimBroker:
    def __init__(self, cost_model=None, s5: pl.DataFrame | None = None,
                 initial_balance: float = 100_000.0, currency: str = "USD") -> None:
        self.costs = cost_model if cost_model is not None else _NoCosts()
        self.currency = currency
        self.balance = float(initial_balance)
        self._cb: list[FillCallback] = []
        self._pending: list[Order] = []
        self._open: dict[str, _Pos] = {}
        self._now: dt.datetime | None = None
        self._mark_prices: Mapping | None = None
        self._seq = {"O": 0, "F": 0, "P": 0, "T": 0}
        self.trades: list[dict] = []
        self.equity_curve: list[tuple[dt.datetime, float]] = []
        self.rejected: list[tuple[Order, str]] = []
        self._s5 = None
        if s5 is not None and s5.height:
            s5 = s5.sort("ts")
            self._s5_ts = np.asarray([_us(t) for t in s5["ts"].to_list()], dtype=np.int64)
            self._s5 = {c: s5[c].to_numpy() for c in _PX}
            self._s5_ts_dt = s5["ts"].to_list()

    # ---- Broker interface -------------------------------------------------------------------------
    def _id(self, kind: str) -> str:
        self._seq[kind] += 1
        return f"{kind}{self._seq[kind]}"

    def submit(self, order: Order) -> Order:
        if self._now is None:
            raise RuntimeError("submit before the first bar: strategies act only after a bar closes")
        order.validate()
        if order.close_position_id is not None and order.close_position_id not in self._open:
            raise ValueError(f"unknown position {order.close_position_id}")
        o = replace(order, id=self._id("O"), ts=self._now)
        self._pending.append(o)
        return o

    def cancel(self, order_id: str) -> bool:
        n = len(self._pending)
        self._pending = [o for o in self._pending if o.id != order_id]
        return len(self._pending) < n

    def pending_orders(self) -> list[Order]:
        return list(self._pending)

    def positions(self) -> list[Position]:
        return [p.pos for p in self._open.values()]

    def account(self) -> Account:
        unreal = sum((self._mark_for(p.pos) - p.pos.entry_price) * p.pos.side * p.pos.units
                     for p in self._open.values()) if self._mark_prices is not None else 0.0
        return Account(self.balance, self.balance + unreal, unreal, len(self._open), self.currency)

    def close_position(self, position_id: str) -> Order:
        p = self._open[position_id].pos
        return self.submit(Order(side=-p.side, units=p.units, close_position_id=position_id))

    def on_fill(self, callback: FillCallback) -> None:
        self._cb.append(callback)

    def on_bar(self, bar: Mapping) -> list[Fill]:
        tc = bar["ts_close"]
        if self._now is not None and tc <= self._now:
            raise ValueError("bars must arrive in strictly increasing ts_close order")
        fills: list[Fill] = []
        due, self._pending = self._pending, []  # orders submitted before this bar
        candles = self._candles(bar) if (due or self._open) else []
        self._now = tc
        self._mark_prices = bar
        for o in (x for x in due if x.type == "market"):
            self._fill_market(o, bar, fills)
        for o in (x for x in due if x.type != "market"):
            if not self._fill_resting(o, bar, candles, fills):
                self._pending.append(o)
        for pid in list(self._open):
            self._check_exit(self._open[pid], bar, candles, fills)
        self.equity_curve.append((tc, self.account().equity))
        return fills

    # ---- internals --------------------------------------------------------------------------------
    def _mark_for(self, p: Position) -> float:
        b = self._mark_prices
        return b["bid_c"] if p.side > 0 else b["ask_c"]

    def _candles(self, bar: Mapping) -> list[dict]:
        if self._s5 is None:
            return []
        lo = int(np.searchsorted(self._s5_ts, _us(bar["ts_open"]), "left"))
        hi = int(np.searchsorted(self._s5_ts, _us(bar["ts_close"]), "left"))  # never reads past the bar
        return [{"ts": self._s5_ts_dt[i], **{c: float(self._s5[c][i]) for c in _PX}} for i in range(lo, hi)]

    def _emit(self, fills, order_id, position_id, ts, bar, side, units, price_raw, kind, reason, rule="none"):
        slip = float(self.costs.slippage(ts, side, kind))
        comm = float(self.costs.commission(units))
        f = Fill(self._id("F"), order_id, position_id, ts, bar["ts_close"], side, units,
                 price_raw + side * slip, reason, slip, comm, rule)
        fills.append(f)
        return f

    def _publish(self, f: Fill) -> None:
        for cb in self._cb:
            cb(f)

    def _open_position(self, o: Order, f: Fill, partial: bool, idx: int | None, fills) -> bool:
        if (o.sl is not None and (f.price - o.sl) * o.side <= 0) or (o.tp is not None and (o.tp - f.price) * o.side <= 0):
            fills.pop()
            self.rejected.append((o, "sl/tp on the wrong side of the entry fill"))
            return False
        pos = Position(f.position_id, o.id, o.side, o.units, f.price, f.ts, o.sl, o.tp, o.tag)
        self._open[pos.id] = _Pos(pos, f.commission, f.slippage, f.bar_ts_close, partial, idx)
        self.balance -= f.commission
        self._publish(f)
        return True

    def _fill_market(self, o: Order, bar: Mapping, fills) -> None:
        ts = max(bar["ts_open"], o.ts)
        if o.close_position_id is not None:
            p = self._open.get(o.close_position_id)
            if p is None:
                self.rejected.append((o, "position already closed"))
                return
            px = bar["bid_o"] if p.pos.side > 0 else bar["ask_o"]
            self._close(p, self._emit(fills, o.id, p.pos.id, ts, bar, o.side, p.pos.units, px, "market", "close"))
            return
        px = bar["ask_o"] if o.side > 0 else bar["bid_o"]
        f = self._emit(fills, o.id, self._id("P"), ts, bar, o.side, o.units, px, "market", "entry")
        self._open_position(o, f, False, 0, fills)

    @staticmethod
    def _touch(o: Order, r: Mapping) -> float | None:
        if o.side > 0:
            if o.type == "limit":
                return min(o.price, r["ask_o"]) if r["ask_l"] <= o.price else None
            return max(o.price, r["ask_o"]) if r["ask_h"] >= o.price else None
        if o.type == "limit":
            return max(o.price, r["bid_o"]) if r["bid_h"] >= o.price else None
        return min(o.price, r["bid_o"]) if r["bid_l"] <= o.price else None

    def _fill_resting(self, o: Order, bar: Mapping, candles: list[dict], fills) -> bool:
        recs = candles if candles else [bar]
        for i, r in enumerate(recs):
            px = self._touch(o, r)
            if px is None:
                continue
            ts = r["ts"] if candles else bar["ts_close"]
            f = self._emit(fills, o.id, self._id("P"), ts, bar, o.side, o.units, px, o.type, "entry")
            self._open_position(o, f, True, i if candles else None, fills)
            return True
        return False

    @staticmethod
    def _hit(p: Position, r: Mapping, entry_rec: bool) -> tuple[bool, bool, bool]:
        """(stop reachable, tp reachable, tp raw) on the executable side; TP ignored in the entry record."""
        if p.side > 0:
            s = p.sl is not None and r["bid_l"] <= p.sl
            t = p.tp is not None and r["bid_h"] >= p.tp
        else:
            s = p.sl is not None and r["ask_h"] >= p.sl
            t = p.tp is not None and r["ask_l"] <= p.tp
        return s, t and not entry_rec, t

    @staticmethod
    def _level_price(p: Position, r: Mapping, kind: str, entry_rec: bool) -> tuple[float, bool]:
        """Fill price for a barrier and whether it was a gap fill (open already through the level)."""
        lvl = p.sl if kind == "stop" else p.tp
        if entry_rec:
            return lvl, False
        eo = r["bid_o"] if p.side > 0 else r["ask_o"]
        through = (eo - lvl) * p.side <= 0 if kind == "stop" else (eo - lvl) * p.side >= 0
        return (eo, True) if through else (lvl, False)

    def _check_exit(self, st: _Pos, bar: Mapping, candles: list[dict], fills) -> None:
        p = st.pos
        partial = st.partial and st.entry_bar_close == bar["ts_close"]
        start = (st.start_idx or 0) if st.entry_bar_close == bar["ts_close"] else 0
        bs, _, braw = self._hit(p, bar, False)
        if not (bs or braw):
            return
        both_bar = bs and braw
        found = None  # (kind, rec, rule, ts, entry_rec)
        for i in range(start, len(candles)):
            c = candles[i]
            er = partial and i == st.start_idx
            s, t, _ = self._hit(p, c, er)
            if s or t:
                rule = "s5_same_candle_stop_first" if (s and t) else ("s5_order" if both_bar else "single_barrier")
                found = ("stop" if s else "tp", c, rule, c["ts"], er)
                break
        if found is None:
            if not bs and partial:
                return  # TP only, inside the entry bar: not honored
            rule = ("s5_incomplete_stop_first" if candles else "no_s5_stop_first") if both_bar else "single_barrier"
            found = ("stop" if bs else "tp", bar, rule, bar["ts_close"], partial)
        kind, rec, rule, ts, er = found
        px, gap = self._level_price(p, rec, kind, er)
        if gap and rec is bar:
            ts = bar["ts_open"]
        f = self._emit(fills, f"X-{p.id}", p.id, ts, bar, -p.side, p.units, px,
                       "stop" if kind == "stop" else "limit", "stop_loss" if kind == "stop" else "take_profit", rule)
        self._close(st, f)

    def _close(self, st: _Pos, f: Fill) -> None:
        p = st.pos
        gross = (f.price - p.entry_price) * p.side * p.units
        self.balance += gross - f.commission
        del self._open[p.id]
        self.trades.append({
            "trade_id": self._id("T"), "position_id": p.id, "order_id": p.order_id, "tag": p.tag,
            "side": p.side, "units": p.units, "entry_ts": p.entry_ts, "entry_price": p.entry_price,
            "exit_ts": f.ts, "exit_price": f.price, "exit_reason": f.reason, "sl": p.sl, "tp": p.tp,
            "gross_pnl": gross, "slippage_cost": (st.entry_slippage + f.slippage) * p.units,
            "commission": st.entry_commission + f.commission,
            "pnl": gross - st.entry_commission - f.commission,
            "risk": abs(p.entry_price - p.sl) * p.units if p.sl is not None else None,
            "tie_rule": f.tie_rule, "entry_bar_close": st.entry_bar_close, "exit_bar_close": f.bar_ts_close,
        })
        self._publish(f)

    def finalize(self, bar: Mapping) -> list[Fill]:
        """Close everything at the last bar's close (bid_c for longs, ask_c for shorts)."""
        fills: list[Fill] = []
        for st in list(self._open.values()):
            side = -st.pos.side
            px = bar["bid_c"] if st.pos.side > 0 else bar["ask_c"]
            self._close(st, self._emit(fills, f"X-{st.pos.id}", st.pos.id, bar["ts_close"], bar, side,
                                       st.pos.units, px, "market", "end_of_data"))
        if fills:
            self.equity_curve[-1] = (bar["ts_close"], self.balance)
        return fills


# ---- runner ---------------------------------------------------------------------------------------
class Strategy(Protocol):
    def on_bar(self, bar: Mapping, broker: Broker) -> None:
        """Called after bar t closed (and after the broker processed it). Orders fill from t+1."""


LEDGER_SCHEMA = {
    "trade_id": pl.Utf8, "position_id": pl.Utf8, "order_id": pl.Utf8, "tag": pl.Utf8, "side": pl.Int8,
    "units": pl.Float64, "entry_ts": pl.Datetime("us", "UTC"), "entry_price": pl.Float64,
    "exit_ts": pl.Datetime("us", "UTC"), "exit_price": pl.Float64, "exit_reason": pl.Utf8,
    "sl": pl.Float64, "tp": pl.Float64, "gross_pnl": pl.Float64, "slippage_cost": pl.Float64,
    "commission": pl.Float64, "pnl": pl.Float64, "risk": pl.Float64, "tie_rule": pl.Utf8,
    "entry_bar_close": pl.Datetime("us", "UTC"), "exit_bar_close": pl.Datetime("us", "UTC"),
}


@dataclass
class BacktestResult:
    """`trades`: ledger (one row per closed trade, `r_multiple` = pnl / initial risk, null without SL;
    pnl is net of slippage-in-price and commission). `equity`: (ts_close, equity) per bar, marked on the
    executable side. `rejected`: orders refused at fill time."""

    trades: pl.DataFrame
    equity: pl.DataFrame
    initial_balance: float
    rejected: list

    def returns(self) -> list[float]:
        """Per-bar simple returns of the equity curve (first bar vs the initial balance)."""
        eq = [self.initial_balance, *self.equity["equity"].to_list()]
        return [b / a - 1.0 for a, b in zip(eq, eq[1:])]

    def daily_returns(self) -> pl.DataFrame:
        """Equity compounded to UTC days: columns date, ret."""
        d = self.equity.group_by(pl.col("ts_close").dt.date().alias("date"), maintain_order=True).agg(
            pl.col("equity").last())
        prev = d["equity"].shift(1).fill_null(self.initial_balance)
        return d.select("date", (pl.col("equity") / prev - 1.0).alias("ret"))

    def metrics(self) -> dict:
        t, eq = self.trades, self.equity["equity"]
        peak = eq.cum_max() if eq.len() else eq
        r = t["r_multiple"].drop_nulls()
        return {
            "n_trades": t.height,
            "net_pnl": float(t["pnl"].sum()) if t.height else 0.0,
            "total_r": float(r.sum()) if r.len() else 0.0,
            "win_rate": float((t["pnl"] > 0).mean()) if t.height else 0.0,
            "commission": float(t["commission"].sum()) if t.height else 0.0,
            "slippage_cost": float(t["slippage_cost"].sum()) if t.height else 0.0,
            "final_equity": float(eq[-1]) if eq.len() else self.initial_balance,
            "max_drawdown": float(((peak - eq) / peak).max()) if eq.len() else 0.0,
        }

    def log(self, experiment: str, params: Mapping, *, folds=None, log_path=None) -> dict:
        """Append this run to the trial log (validation.trials.log_trial) with per-bar returns."""
        from tcn_alpha.validation import trials

        return trials.log_trial(experiment, {**params, "initial_balance": self.initial_balance}, folds=folds,
                                returns=self.returns(), metrics=self.metrics(), log_path=log_path)


def run_backtest(
    bars: pl.DataFrame, strategy: Strategy, *, s5: pl.DataFrame | None = None, cost_model=None,
    initial_balance: float = 100_000.0, close_at_end: bool = True, purpose: str = "development",
    instrument: str = "EURUSD", token=None,
) -> BacktestResult:
    """Replay `bars` (ts_close order) through a SimBroker, calling `strategy.on_bar` after each bar.
    Data passes the sealed-holdout guard here too; prefer `load_data` for real data."""
    splits.guard(bars, purpose, instrument=instrument, token=token)
    if s5 is not None:
        splits.guard(s5, purpose, instrument=instrument, token=token, time_cols=("ts",))
    if bars.height == 0:
        raise ValueError("no bars")
    if not bars["ts_close"].is_sorted() or bars["ts_close"].n_unique() != bars.height:
        raise ValueError("bars must be sorted by strictly increasing ts_close")
    broker = SimBroker(cost_model, s5, initial_balance)
    last = None
    for last in bars.iter_rows(named=True):
        broker.on_bar(last)
        strategy.on_bar(last, broker)
    if close_at_end:
        broker.finalize(last)
    trades = pl.DataFrame(broker.trades, schema=LEDGER_SCHEMA).with_columns(
        (pl.col("pnl") / pl.col("risk")).alias("r_multiple"))
    equity = pl.DataFrame(broker.equity_curve, schema={"ts_close": pl.Datetime("us", "UTC"),
                                                       "equity": pl.Float64}, orient="row")
    return BacktestResult(trades, equity, float(initial_balance), broker.rejected)


def load_data(instrument: str, tf: str, start: dt.datetime, end: dt.datetime | None, purpose: str, *,
              token=None, root=None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Bars and S5 candles for [start, end), loaded only through the sealed-holdout guard."""
    bars = splits.load_bars(instrument, tf, start, end, purpose, token=token, root=root)
    if end is None:
        end = splits.SPLIT.sealed_start if token is None else dt.datetime(2100, 1, 1, tzinfo=dt.timezone.utc)
    splits.guard((start, end - _US), purpose, instrument=instrument, token=token)
    end_date = (end + dt.timedelta(days=1)).date() if end.time() != dt.time(0) else end.date()
    s5 = candles.load(root or config.data_dir(), instrument, "S5", start.date(), end_date)
    s5 = s5.filter((pl.col("ts") >= start) & (pl.col("ts") < end))
    return bars, splits.guard(s5, purpose, instrument=instrument, token=token, time_cols=("ts",))
