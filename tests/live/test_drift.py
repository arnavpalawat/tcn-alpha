import dataclasses
import datetime as dt
import json

import polars as pl
import pytest

from tcn_alpha.backtest.broker import Broker, Fill, Order, Position
from tcn_alpha.backtest.costs import CostModel
from tcn_alpha.live import drift, risk
from tcn_alpha.live.execution import Reconciliation

UTC = dt.timezone.utc
T = dt.datetime(2026, 12, 16, 15, 0, tzinfo=UTC)  # Wed 10:00 NY: liquid hours, no rollover, no news
PROFILE = pl.DataFrame({"regime": ["winter"], "utc_minute": [900], "median": [1.0]})


class Quote:
    def __init__(self, bid, ask):
        self.bid, self.ask = bid, ask


class FakeBroker:
    """Minimal Broker: ids assigned on submit, fills scripted per on_bar."""

    def __init__(self):
        self.n, self.queue, self._pos = 0, [], {}

    def submit(self, order):
        self.n += 1
        return dataclasses.replace(order, id=f"o{self.n}", ts=T)

    def close_position(self, pid):
        self.n += 1
        p = self._pos[pid]
        return Order(side=-p.side, units=p.units, close_position_id=pid, id=f"c{self.n}", ts=T)

    def positions(self):
        return list(self._pos.values())

    def cancel(self, order_id):
        return False

    def pending_orders(self):
        return []

    def account(self):
        return None

    def on_fill(self, cb):
        pass

    def on_bar(self, bar):
        out, self.queue = self.queue, []
        return out


def fill(fid, order_id, pos_id, side, price, reason):
    return Fill(id=fid, order_id=order_id, position_id=pos_id, ts=T, bar_ts_close=T, side=side, units=1000,
                price=price, reason=reason, slippage=0.0, commission=0.0)


def tracked(quote=Quote(1.10000, 1.10010), rm=None):
    fb = FakeBroker()
    return fb, drift.TrackedBroker(fb, "EUR_USD", lambda: quote, CostModel.from_profile(PROFILE), rm)


def test_is_a_broker():
    assert isinstance(tracked()[1], Broker)


def test_market_entry_and_exits_measured_against_backtest_reference():
    fb, tb = tracked()
    o = tb.submit(Order(side=1, units=1000, sl=1.09800, tp=1.10500))
    fb.queue = [fill("f1", o.id, "p1", 1, 1.10012, "entry")]  # paid 0.2 pip above the ask
    tb.on_bar({"ts_close": T})
    fb.queue = [fill("f2", "sl1", "p1", -1, 1.09795, "stop_loss")]  # stop filled 0.5 pip through the level
    tb.on_bar({"ts_close": T})
    o2 = tb.submit(Order(side=-1, units=1000, tp=1.09500))
    fb.queue = [fill("f3", o2.id, "p2", -1, 1.09998, "entry"), fill("f4", "tp2", "p2", 1, 1.09498, "take_profit")]
    tb.on_bar({"ts_close": T})
    r = {x.fill_id: x for x in tb.records}
    assert (r["f1"].kind, r["f1"].reference, r["f1"].adverse_pips, r["f1"].assumed_pips) == ("market", 1.10010, 0.2, 0.1)
    assert (r["f2"].kind, r["f2"].reference, r["f2"].adverse_pips, r["f2"].assumed_pips) == ("stop", 1.09800, 0.5, 0.2)
    assert r["f3"].reference == 1.10000 and r["f3"].adverse_pips == pytest.approx(0.2)  # sell at bid 1.10000
    assert (r["f4"].kind, r["f4"].adverse_pips, r["f4"].assumed_pips) == ("limit", -0.2, 0.0)  # TP price improvement


def test_close_uses_quote_on_the_closing_side_and_unknown_fills_are_untracked():
    fb, tb = tracked(Quote(1.10100, 1.10110))
    fb._pos["p9"] = Position("p9", "o0", 1, 1000, 1.1, T, None, None)
    c = tb.close_position("p9")
    fb.queue = [fill("f1", c.id, "p9", -1, 1.10098, "close"), fill("f2", "mystery", "p8", 1, 1.1, "entry")]
    tb.on_bar({"ts_close": T})
    r = {x.fill_id: x for x in tb.records}
    assert r["f1"].reference == 1.10100 and r["f1"].adverse_pips == pytest.approx(0.2)
    assert r["f2"].adverse_pips is None and drift.fill_stats(tb.records)["untracked"] == 1


def test_slippage_feeds_divergence_kill_but_limits_do_not():
    rm = risk.RiskManager(equity=10_000, baseline=risk.BacktestBaseline(mean_R_p5=-9, assumed_slippage_pips=0.1))
    fb, tb = tracked(rm=rm)
    for i in range(30):
        o = tb.submit(Order(side=1, units=1000, tp=1.2))
        fb.queue = [fill(f"e{i}", o.id, f"p{i}", 1, 1.10030, "entry"),  # 2 pips worse than the ask
                    fill(f"t{i}", "tp", f"p{i}", -1, 1.2, "take_profit")]
        tb.on_bar({"ts_close": T})
    assert rm.killed and "slippage" in rm.killed and len(rm._slippage) == 30  # 30 market fills, no limit fills


def test_daily_report_flags_each_kind_of_drift_and_writes_files(tmp_path):
    fb, tb = tracked()
    o = tb.submit(Order(side=1, units=1000))
    fb.queue = [fill("f1", o.id, "p1", 1, 1.10011, "entry")]  # 0.1 pip: exactly as assumed
    tb.on_bar({"ts_close": T})
    good = type("A", (), {"ok": True})()
    rep = drift.daily_report("EUR_USD", T.date(), tb.records, {"M5": good}, Reconciliation(), risk.RiskManager(equity=1))
    assert rep["ok"] and rep["fills"]["market"]["ratio"] == pytest.approx(1.0)
    out = drift.write_report(tmp_path, rep, tb.records)
    assert out == tmp_path / "drift" / "EUR_USD" / "2026-12-16"
    assert "Overall: OK" in (out / "report.md").read_text()
    assert json.loads((out / "report.json").read_text())["ok"] is True
    assert pl.read_parquet(out / "fills.parquet").height == 1
    bad = type("A", (), {"ok": False})()
    assert not drift.daily_report("EUR_USD", T.date(), tb.records, {"M5": bad})["ok"]
    assert not drift.daily_report("EUR_USD", T.date(), tb.records, reconciliation=Reconciliation(venue_only_trades=("9",)))["ok"]
    fb.queue = [fill("f2", tb.submit(Order(side=1, units=1000)).id, "p2", 1, 1.10050, "entry")]  # 4 pips
    tb.on_bar({"ts_close": T})
    rep2 = drift.daily_report("EUR_USD", T.date(), tb.records)
    assert not rep2["ok"] and rep2["slippage_over_2x"] == ["market"]
    assert "DRIFT" in drift.render_markdown(rep2)
