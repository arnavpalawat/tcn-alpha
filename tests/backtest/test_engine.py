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
        # mirrors the real P2.1 contract: tz-aware ts, side +-1, known kind, non-negative magnitude
        if ts.tzinfo is None or side not in (1, -1) or kind not in self.k:
            raise ValueError("bad slippage() arguments")
        self.calls.append((ts, side, kind))
        assert self.k[kind] >= 0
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


# ---- same-bar SL + TP: tie resolution -----------------------------------------------------------
def tie_run(candles, entry_bar=None, order=None):
    """Long entered at bar 1 open (ask 1.1002); bar 2 range covers both SL 1.0990 and TP 1.1010."""
    bars = [bar(0, 1.1, 1.1, 1.1, 1.1), bar(1, 1.1000, 1.1001, 1.0999, 1.1000),
            bar(2, 1.1000, 1.1012, 1.0988, 1.1000)]
    b = SimBroker(s5=frame(candles) if candles else None)
    feed(b, bars, {0: [order or Order(side=1, units=1, sl=1.0990, tp=1.1010)]})
    return b


def test_same_bar_tp_first_in_s5_order():
    b = tie_run([s5(2, 3, 1.1000, 1.1012, 1.1000, 1.1011), s5(2, 9, 1.1011, 1.1011, 1.0988, 1.0990)])
    (t,) = b.trades
    assert t["exit_reason"] == "take_profit" and t["tie_rule"] == "s5_order"
    assert t["exit_price"] == pytest.approx(1.1010) and t["exit_ts"] == T0 + 2 * M5 + dt.timedelta(seconds=15)


def test_same_bar_sl_first_in_s5_order():
    b = tie_run([s5(2, 2, 1.1000, 1.1000, 1.0988, 1.0990), s5(2, 8, 1.0990, 1.1012, 1.0990, 1.1010)])
    (t,) = b.trades
    assert t["exit_reason"] == "stop_loss" and t["tie_rule"] == "s5_order"
    assert t["exit_price"] == pytest.approx(1.0990)


def test_both_in_one_s5_candle_is_stop_first():
    b = tie_run([s5(2, 4, 1.1000, 1.1012, 1.0988, 1.1000)])
    (t,) = b.trades
    assert t["exit_reason"] == "stop_loss" and t["tie_rule"] == "s5_same_candle_stop_first"


def test_missing_s5_is_stop_first():
    for candles in (None, [s5(0, 0, 1.1, 1.1, 1.1, 1.1)]):  # no S5 at all / none inside bar 2
        (t,) = tie_run(candles).trades
        assert t["exit_reason"] == "stop_loss" and t["tie_rule"] == "no_s5_stop_first"
        assert t["exit_ts"] == T0 + 3 * M5


def test_s5_inconsistent_with_bar_is_stop_first():
    (t,) = tie_run([s5(2, 4, 1.1000, 1.1001, 1.0999, 1.1000)]).trades
    assert t["exit_reason"] == "stop_loss" and t["tie_rule"] == "s5_incomplete_stop_first"


def test_stop_gapped_inside_bar_fills_at_s5_open():
    b = tie_run([s5(2, 0, 1.1000, 1.1001, 1.0999, 1.1000), s5(2, 6, 1.0970, 1.0971, 1.0968, 1.0969)])
    (t,) = b.trades
    assert t["exit_price"] == pytest.approx(1.0970) and t["exit_reason"] == "stop_loss"


def test_limit_entry_bar_ignores_tp_but_honors_sl():
    # limit buy at 1.1000 fills in the same bar whose range also reaches TP and SL; TP could have
    # preceded the fill, so only the SL counts. Without S5 that is stop-first.
    bars = [bar(0, 1.1, 1.1, 1.1, 1.1), bar(1, 1.1010, 1.1020, 1.0980, 1.1000)]
    b = SimBroker()
    feed(b, bars, {0: [Order(side=1, units=1, type="limit", price=1.1000, sl=1.0990, tp=1.1015)]})
    assert b.trades[0]["exit_reason"] == "stop_loss" and b.trades[0]["tie_rule"] == "no_s5_stop_first"
    b = SimBroker()
    feed(b, [bars[0], bar(1, 1.1010, 1.1020, 1.0998, 1.1015)],
         {0: [Order(side=1, units=1, type="limit", price=1.1000, sl=1.0990, tp=1.1015)]})
    assert b.trades == [] and len(b.positions()) == 1  # TP-only in the entry bar is not honored


def test_close_position_and_rejected_bad_stop():
    bars = [bar(0, 1.1, 1.1, 1.1, 1.1), bar(1, 1.1000, 1.1002, 1.0998, 1.1000), bar(2, 1.1010, 1.1011, 1.1009, 1.1010)]
    b = SimBroker()
    feed(b, bars[:2], {0: [Order(side=1, units=1000, tag="x")]})
    b.close_position(b.positions()[0].id)
    (f,) = b.on_bar(bars[2])
    assert f.reason == "close" and f.side == -1 and f.price == pytest.approx(1.1010)
    assert b.trades[0]["tag"] == "x" and b.positions() == []
    b = SimBroker()  # long whose SL is above the entry fill is rejected, not opened
    feed(b, bars[:2], {0: [Order(side=1, units=1, sl=1.2000)]})
    assert b.positions() == [] and len(b.rejected) == 1


def test_order_validation():
    with pytest.raises(ValueError):
        Order(side=1, units=1, type="limit").validate()
    with pytest.raises(ValueError):
        Order(side=1, units=1, sl=1.2, tp=1.1).validate()
    with pytest.raises(ValueError):
        Order(side=0, units=1).validate()


# ---- runner: ledger, equity, determinism, look-ahead, guard, trial log ----------------------------
import random  # noqa: E402

from tcn_alpha.backtest.engine import load_data, run_backtest  # noqa: E402
from tcn_alpha.data import splits  # noqa: E402
from tcn_alpha.validation import trials  # noqa: E402


def synth(n_bars, seed=7):
    """Random-walk S5 bid/ask candles (60 per M5 bar) and the M5 bars aggregated from them."""
    rng, mid, rows, bars = random.Random(seed), 1.1000, [], []
    for i in range(n_bars):
        cs = []
        for k in range(60):
            o = mid
            pts = [o] + [o + rng.gauss(0, 0.00004) for _ in range(3)]
            mid = pts[-1]
            cs.append(s5(i, k, o, max(pts), min(pts), mid))
        rows += cs
        bars.append({"ts_open": T0 + i * M5, "ts_close": T0 + (i + 1) * M5,
                     **{f"{s}_{k}": v for s in ("bid", "ask") for k, v in (
                         ("o", cs[0][f"{s}_o"]), ("h", max(c[f"{s}_h"] for c in cs)),
                         ("l", min(c[f"{s}_l"] for c in cs)), ("c", cs[-1][f"{s}_c"]))}})
    return pl.DataFrame(bars), pl.DataFrame(rows)


class Roller:
    """Deterministic strategy: every 7th bar, if flat and nothing pending, alternate long/short."""

    def __init__(self):
        self.n = 0

    def on_bar(self, b, broker):
        self.n += 1
        if self.n % 7 == 0 and not broker.positions() and not broker.pending_orders():
            side = 1 if (self.n // 7) % 2 else -1
            m = (b["bid_c"] + b["ask_c"]) / 2
            broker.submit(Order(side=side, units=10_000, sl=m - side * 0.0006, tp=m + side * 0.0008))


COSTS = dict(market=0.00002, stop=0.00004, limit=0.0, comm=0.5)


def test_runs_are_deterministic_and_ledger_is_consistent():
    bars, cs = synth(300)
    r1 = run_backtest(bars, Roller(), s5=cs, cost_model=Costs(**COSTS))
    r2 = run_backtest(bars, Roller(), s5=cs, cost_model=Costs(**COSTS))
    assert r1.trades.height > 5 and r1.trades.equals(r2.trades) and r1.equity.equals(r2.equity)
    t = r1.trades
    assert (t["exit_ts"] >= t["entry_ts"]).all() and (t["entry_ts"] >= bars["ts_open"][0]).all()
    assert (t["exit_bar_close"] >= t["entry_bar_close"]).all()
    assert (t["entry_bar_close"] > bars["ts_close"][0]).all()  # nothing fills on the bar it was ordered at
    pnl = (t["exit_price"] - t["entry_price"]) * t["side"] * t["units"] - t["commission"]
    assert (pnl - t["pnl"]).abs().max() < 1e-9
    assert (t["r_multiple"] - t["pnl"] / t["risk"]).abs().max() < 1e-12
    assert set(t["tie_rule"]) <= {"none", "single_barrier", "s5_order", "s5_same_candle_stop_first",
                                  "no_s5_stop_first", "s5_incomplete_stop_first"}
    # equity: ends at initial balance + sum of net trade pnl (everything closed at the end)
    assert r1.equity["equity"][-1] == pytest.approx(100_000 + t["pnl"].sum())
    assert r1.equity.height == bars.height and r1.equity["ts_close"].equals(bars["ts_close"])
    assert t["commission"].sum() == pytest.approx(0.5 * 2 * t.height)
    rets = r1.returns()
    assert len(rets) == bars.height
    assert (1 + pl.Series(rets)).product() == pytest.approx(r1.equity["equity"][-1] / 100_000)
    assert r1.daily_returns().height >= 1


def test_open_trade_is_marked_on_executable_side_and_closed_at_end():
    bars = [bar(0, 1.1, 1.1, 1.1, 1.1), bar(1, 1.1000, 1.1005, 1.0995, 1.1004)]
    seen = []

    class S:
        def on_bar(self, b, broker):
            if not seen:
                broker.submit(Order(side=1, units=10_000))
            seen.append(broker.account())

    r = run_backtest(pl.DataFrame(bars), S(), initial_balance=1000.0)
    assert seen[1].open_positions == 1 and seen[1].unrealized_pnl == pytest.approx((1.1004 - 1.1002) * 10_000)
    assert r.trades["exit_reason"].to_list() == ["end_of_data"]
    assert r.trades["exit_price"][0] == pytest.approx(1.1004) and r.trades["tie_rule"][0] == "none"
    assert r.equity["equity"][-1] == pytest.approx(1000.0 + (1.1004 - 1.1002) * 10_000)


def test_no_lookahead_truncation_and_future_corruption():
    bars, cs = synth(300)
    k = 150
    cut = bars["ts_close"][k - 1]
    full = run_backtest(bars, Roller(), s5=cs, cost_model=Costs(**COSTS), close_at_end=False)
    trunc = run_backtest(bars.head(k), Roller(), s5=cs.filter(pl.col("ts") < cut),
                         cost_model=Costs(**COSTS), close_at_end=False)
    # corrupt EVERYTHING after the cut (bars and S5), keep the shapes
    bad_b = bars.with_columns([pl.when(pl.col("ts_close") > cut).then(pl.col(c) + 0.05).otherwise(pl.col(c)).alias(c)
                               for c in bars.columns if c.startswith(("bid_", "ask_"))])
    bad_s = cs.with_columns([pl.when(pl.col("ts") >= cut).then(pl.col(c) - 0.05).otherwise(pl.col(c)).alias(c)
                             for c in cs.columns if c.startswith(("bid_", "ask_"))])
    corrupt = run_backtest(bad_b, Roller(), s5=bad_s, cost_model=Costs(**COSTS), close_at_end=False)
    done = lambda r: r.trades.filter(pl.col("exit_bar_close") <= cut)  # noqa: E731
    assert done(trunc).height > 2
    assert done(full).equals(done(trunc)) and done(full).equals(done(corrupt))
    assert full.equity.head(k).equals(trunc.equity) and full.equity.head(k).equals(corrupt.equity.head(k))


def test_bars_must_be_ordered_and_sealed_dates_blocked(tmp_path):
    bars, _ = synth(3)
    with pytest.raises(ValueError):
        run_backtest(bars.reverse(), Roller())
    sealed = bars.with_columns((pl.col("ts_open") + dt.timedelta(days=3650)).alias("ts_open"),
                               (pl.col("ts_close") + dt.timedelta(days=3650)).alias("ts_close"))
    assert sealed["ts_close"][0] >= splits.SPLIT.sealed_start
    with pytest.raises(splits.HoldoutViolation):
        run_backtest(sealed, Roller())
    with pytest.raises(splits.HoldoutViolation):
        load_data("EURUSD", "M5", dt.datetime(2023, 6, 1, tzinfo=dt.timezone.utc),
                  dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc), "development", root=tmp_path)
    with pytest.raises(splits.HoldoutViolation):
        run_backtest(bars, Roller(), instrument="GBPUSD")


def test_result_logs_as_trial(tmp_path):
    bars, cs = synth(120)
    r = run_backtest(bars, Roller(), s5=cs, cost_model=Costs(**COSTS))
    rec = r.log("p22_synthetic", {"strategy": "roller", "every": 7}, log_path=tmp_path / "t.jsonl")
    (got,) = trials.read_trials(log_path=tmp_path / "t.jsonl")
    assert got == rec and len(got["returns"]) == bars.height
    assert got["metrics"]["n_trades"] == r.trades.height and got["params"]["every"] == 7
