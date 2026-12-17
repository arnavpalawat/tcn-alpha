"""Synthetic-data tests for the bid/ask simulator (P2.2). No real data."""

import datetime as dt

import polars as pl
import pytest

from tcn_alpha.backtest.broker import Broker, Order
from tcn_alpha.backtest.engine import SimBroker

T0 = dt.datetime(2015, 3, 2, 10, 0, tzinfo=dt.timezone.utc)
M5 = dt.timedelta(minutes=5)
SPR = 0.0002  # full spread in price units


def bar(i, o, h, l, c, spr=SPR):
    """Bar i of an M5 series. Bid OHLC given; ask = bid + spr."""
    return {"ts_open": T0 + i * M5, "ts_close": T0 + (i + 1) * M5,
            **{f"bid_{k}": v for k, v in zip("ohlc", (o, h, l, c))},
            **{f"ask_{k}": v + spr for k, v in zip("ohlc", (o, h, l, c))}}


def s5(bar_i, k, o, h, l, c, spr=SPR):
    """The k-th S5 candle (0..59) of bar `bar_i`."""
    return {"ts": T0 + bar_i * M5 + dt.timedelta(seconds=5 * k),
            **{f"bid_{n}": v for n, v in zip("ohlc", (o, h, l, c))},
            **{f"ask_{n}": v + spr for n, v in zip("ohlc", (o, h, l, c))}}


def frame(rows):
    return pl.DataFrame(rows)


class Costs:
    """Fake cost model: fixed adverse slippage per kind, flat commission per fill."""

    def __init__(self, market=0.0, stop=0.0, limit=0.0, comm=0.0):
        self.k, self.comm, self.calls = {"market": market, "stop": stop, "limit": limit}, comm, []

    def spread(self, ts):
        return SPR

    def slippage(self, ts, side, kind):
        self.calls.append((ts, side, kind))
        return self.k[kind]

    def commission(self, units):
        return self.comm

    def round_trip_pips(self, ts):
        return 1.0


def feed(broker, bars, submit_at=None):
    """Drive bars; submit_at maps bar index -> list of Orders submitted after that bar closes."""
    fills = []
    for i, b in enumerate(bars):
        fills += broker.on_bar(b)
        for o in (submit_at or {}).get(i, []):
            broker.submit(o)
    return fills


def test_simbroker_satisfies_protocol():
    assert isinstance(SimBroker(), Broker)


def test_submit_requires_a_bar_and_stamps_id_and_ts():
    b = SimBroker()
    with pytest.raises(RuntimeError):
        b.submit(Order(side=1, units=1000))
    b.on_bar(bar(0, 1.1, 1.1, 1.1, 1.1))
    o = b.submit(Order(side=1, units=1000))
    assert o.id and o.ts == T0 + M5 and b.pending_orders() == [o]


def test_market_fills_at_t_plus_1_open_on_ask_and_bid():
    bars = [bar(0, 1.1000, 1.1005, 1.0995, 1.1002), bar(1, 1.1010, 1.1020, 1.1005, 1.1015),
            bar(2, 1.1015, 1.1030, 1.1010, 1.1020)]
    b = SimBroker()
    seen = []
    b.on_fill(seen.append)
    fills = feed(b, bars, {0: [Order(side=1, units=1000), Order(side=-1, units=2000)]})
    assert [f.bar_ts_close for f in fills] == [bars[1]["ts_close"]] * 2  # not bar 0
    buy, sell = fills
    assert buy.price == pytest.approx(1.1010 + SPR) and sell.price == pytest.approx(1.1010)
    assert buy.ts == bars[1]["ts_open"] and seen == fills
    assert len(b.positions()) == 2


def test_order_submitted_at_t_never_fills_at_t():
    b = SimBroker()
    b.on_bar(bar(0, 1.1, 1.1, 1.1, 1.1))
    b.submit(Order(side=1, units=1))
    assert b.positions() == [] and len(b.pending_orders()) == 1


def test_slippage_and_commission_via_cost_model():
    costs = Costs(market=0.0001, stop=0.0003, limit=0.00005, comm=2.0)
    bars = [bar(0, 1.1000, 1.1002, 1.0998, 1.1000), bar(1, 1.1000, 1.1002, 1.0990, 1.0992)]
    b = SimBroker(costs, initial_balance=10_000)
    feed(b, bars, {0: [Order(side=1, units=10_000, sl=1.0995)]})
    (t,) = b.trades
    assert t["exit_reason"] == "stop_loss"
    assert t["entry_price"] == pytest.approx(1.1000 + SPR + 0.0001)  # ask + market slip
    assert t["exit_price"] == pytest.approx(1.0995 - 0.0003)  # SL level, sell on bid minus stop slip
    assert t["commission"] == 4.0
    assert t["slippage_cost"] == pytest.approx((0.0001 + 0.0003) * 10_000)
    gross = (t["exit_price"] - t["entry_price"]) * 10_000
    assert t["pnl"] == pytest.approx(gross - 4.0) and b.balance == pytest.approx(10_000 + gross - 4.0)
    assert [c[2] for c in costs.calls] == ["market", "stop"] and [c[1] for c in costs.calls] == [1, -1]


def test_long_sl_tp_use_bid_short_use_ask():
    # bid low touches 1.0990, ask low = 1.0992; long SL at 1.0991 must trigger on the bid, short TP
    # at 1.0991 must NOT (ask low 1.0992 never reaches it).
    bars = [bar(0, 1.1, 1.1, 1.1, 1.1), bar(1, 1.1000, 1.1001, 1.0990, 1.0995)]
    b = SimBroker()
    feed(b, bars, {0: [Order(side=1, units=1, sl=1.0991), Order(side=-1, units=1, tp=1.0991)]})
    assert [t["side"] for t in b.trades] == [1] and b.trades[0]["exit_reason"] == "stop_loss"
    assert len(b.positions()) == 1 and b.positions()[0].side == -1
    # short SL on ask high, long TP on bid high
    bars = [bar(0, 1.1, 1.1, 1.1, 1.1), bar(1, 1.1000, 1.1010, 1.0999, 1.1005)]
    b = SimBroker()
    feed(b, bars, {0: [Order(side=1, units=1, tp=1.1010), Order(side=-1, units=1, sl=1.1009)]})
    assert {(t["side"], t["exit_reason"]) for t in b.trades} == {(1, "take_profit"), (-1, "stop_loss")}


def test_gap_through_stop_fills_at_open_not_level():
    bars = [bar(0, 1.1, 1.1, 1.1, 1.1), bar(1, 1.1000, 1.1002, 1.0998, 1.1000),
            bar(2, 1.0950, 1.0960, 1.0940, 1.0955)]
    b = SimBroker()
    feed(b, bars, {0: [Order(side=1, units=1, sl=1.0990, tp=1.1100)]})
    (t,) = b.trades
    assert t["exit_price"] == pytest.approx(1.0950) and t["exit_ts"] == bars[2]["ts_open"]
    assert t["tie_rule"] == "single_barrier"


def test_gap_through_tp_fills_at_open():
    bars = [bar(0, 1.1, 1.1, 1.1, 1.1), bar(1, 1.1000, 1.1002, 1.0998, 1.1000),
            bar(2, 1.1060, 1.1070, 1.1055, 1.1065)]
    b = SimBroker()
    feed(b, bars, {0: [Order(side=1, units=1, sl=1.0990, tp=1.1050)]})
    assert b.trades[0]["exit_price"] == pytest.approx(1.1060) and b.trades[0]["exit_reason"] == "take_profit"


def test_limit_and_stop_entries():
    bars = [bar(0, 1.1000, 1.1002, 1.0998, 1.1000), bar(1, 1.1000, 1.1004, 1.0990, 1.0995),
            bar(2, 1.0995, 1.1020, 1.0994, 1.1015)]
    b = SimBroker()
    feed(b, bars, {0: [Order(side=1, units=1, type="limit", price=1.0993),  # ask low 1.0992 <= 1.0993
                       Order(side=1, units=1, type="limit", price=1.0980),  # never touched
                       Order(side=1, units=1, type="stop", price=1.1010)]})  # ask high bar2 1.1022
    assert [p.entry_price for p in b.positions()] == [pytest.approx(1.0993), pytest.approx(1.1010)]
    assert len(b.pending_orders()) == 1
    assert b.cancel(b.pending_orders()[0].id) and not b.pending_orders()


def test_gapped_limit_fills_at_better_open_and_stop_entry_at_worse_open():
    bars = [bar(0, 1.1, 1.1, 1.1, 1.1), bar(1, 1.0900, 1.0910, 1.0890, 1.0900)]
    b = SimBroker()
    feed(b, bars, {0: [Order(side=1, units=1, type="limit", price=1.0950),
                       Order(side=-1, units=1, type="stop", price=1.0950)]})
    px = {p.side: p.entry_price for p in b.positions()}
    assert px[1] == pytest.approx(1.0900 + SPR) and px[-1] == pytest.approx(1.0900)
