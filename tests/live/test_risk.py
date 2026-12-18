import datetime as dt
import math

import pytest

from tcn_alpha.live import risk
from tcn_alpha.live.feed import Health

UTC = dt.timezone.utc
CFG = risk.RiskConfig()
WED = dt.datetime(2026, 12, 16, 15, 0, tzinfo=UTC)


def test_kelly_formula_and_bounds():
    # +2R wins 40%, -1R losses 60%: mean 0.2, E[R^2] = 0.4*4 + 0.6*1 = 2.2 -> f* = 0.0909
    r = [2.0] * 40 + [-1.0] * 60
    assert risk.kelly(r) == pytest.approx(0.2 / 2.2)
    assert risk.kelly([-1.0, -1.0, 0.5]) == 0.0 and risk.kelly([]) == 0.0


def test_sizing_fixed_until_reliable_then_quarter_kelly_capped():
    assert risk.risk_fraction([]) == risk.Sizing(0.005, "fixed")
    strong = [3.0] * 60 + [-1.0] * 40  # mean 1.4, E[R^2]=5.8 -> f*=0.241, quarter=0.060 -> cap 1%
    assert risk.risk_fraction(strong[:99]).mode == "fixed"  # 99 trades: not yet reliable, qk > 0.5%
    assert risk.risk_fraction(strong) == risk.Sizing(0.01, "kelly")
    modest = [2.0] * 40 + [-1.0] * 60  # mean 0.2R, sd 1.47: f*=0.0909, quarter = 0.0227
    assert risk.risk_fraction(modest * 2).mode == "fixed"  # 200 trades: CI lower bound -0.004, not yet reliable
    s = risk.risk_fraction(modest * 3)  # 300 trades: lower bound +0.034 -> reliable, capped at 1%
    assert s.mode == "kelly" and s.risk == 0.01


def test_sizing_kelly_lowers_risk_early_and_stops_on_negative_edge():
    thin = [1.0] * 101 + [-1.0] * 99  # mean 0.01 -> quarter 0.0025, CI lower < 0 -> kelly_lowered
    s = risk.risk_fraction(thin)
    assert s.mode == "kelly_lowered" and s.risk == pytest.approx(0.0025)
    assert risk.risk_fraction([-1.0] * 20 + [1.0] * 15) == risk.Sizing(0.0, "non_positive_edge_estimate")
    assert risk.risk_fraction([-1.0] * 10).mode == "fixed"  # < 30 trades: Kelly not trusted at all


def test_edge_lower_bound():
    r = [1.0, -1.0] * 50
    assert risk.edge_lower_bound(r) == pytest.approx(0 - risk.Z95 * math.sqrt(100 / 99) / 10)
    assert risk.edge_lower_bound([1.0]) == -math.inf


def test_units_quote_and_base_usd_and_leverage_cap():
    # EUR_USD: 10k equity, 0.5% = $50 at risk, 20-pip stop -> 50 / 0.0020 = 25,000 units
    assert risk.units_for_risk(10_000, 0.005, 1.1000, 1.0980, "EUR_USD") == 25_000
    # USD_JPY: 20 pips = 0.20 JPY/unit = 0.20/150 USD -> 50 / 0.001333 = 37,500 units
    assert risk.units_for_risk(10_000, 0.005, 150.00, 149.80, "USD_JPY") == 37_500
    # leverage: 2-pip stop wants 250k units = $275k notional > 50x10k/2 = $250k -> capped
    assert risk.units_for_risk(10_000, 0.005, 1.1000, 1.0998, "EUR_USD") == int(250_000 / 1.1)
    assert risk.units_for_risk(10_000, 0.005, 1.1, 1.1, "EUR_USD") == 0
    with pytest.raises(ValueError):
        risk.units_for_risk(10_000, 0.005, 0.85, 0.84, "EUR_GBP")


def test_fx_day_rolls_at_17_ny():
    assert risk.fx_day(dt.datetime(2026, 12, 16, 21, 59, tzinfo=UTC)) == dt.date(2026, 12, 16)  # 16:59 EST
    assert risk.fx_day(dt.datetime(2026, 12, 16, 22, 0, tzinfo=UTC)) == dt.date(2026, 12, 17)   # 17:00 EST


def gate(m, inst="EUR_USD", open_=None, health=None, now=WED):
    return m.check_entry(inst, 1.1000, 1.0980, now, open_ or {}, health)


def test_happy_path_and_exposure_rules():
    m = risk.RiskManager(equity=10_000)
    d = gate(m)
    assert d.allowed and d.units == 25_000 and d.sizing_mode == "fixed"
    assert not gate(m, open_={"EUR_USD": 1}).allowed  # FIFO/no-hedging: one per pair
    assert gate(m, open_={"GBP_USD": 1}).allowed
    d = gate(m, open_={"GBP_USD": 1, "USD_JPY": 1})
    assert not d.allowed and any("2 positions" in r for r in d.reasons)


def test_drawdown_kill_needs_human_reenable():
    m = risk.RiskManager(equity=10_000)
    m.update_equity(11_000)
    m.update_equity(9_950)  # 9.55% from peak: still fine
    assert gate(m).allowed
    m.update_equity(9_890)  # 10.09% -> killed
    assert not gate(m).allowed and m.killed.startswith("max_drawdown")
    m.update_equity(11_500)  # recovery does not auto-clear
    assert not gate(m).allowed
    with pytest.raises(PermissionError):
        m.reenable("yes")
    m.reenable("I have reviewed the kill reason")
    assert gate(m).allowed and m.drawdown == 0


def test_daily_loss_limit_resets_next_fx_day():
    m = risk.RiskManager(equity=10_000)
    m.record_close(-1.0, WED)
    m.record_close(-1.0, WED + dt.timedelta(hours=1))
    assert not gate(m, now=WED + dt.timedelta(hours=2)).allowed
    next_day = WED + dt.timedelta(hours=8)  # 23:00 UTC = 18:00 EST: next FX day
    assert gate(m, now=next_day).allowed


def test_feed_health_blocks_entries_only_while_unhealthy():
    m = risk.RiskManager(equity=10_000)
    assert not gate(m, health=Health(False, ("stale:EUR_USD",))).allowed
    assert gate(m, health=Health(True, ())).allowed


def test_divergence_kills_on_expectancy_and_slippage():
    base = risk.BacktestBaseline(mean_R_p5=0.0, assumed_slippage_pips=0.2)
    m = risk.RiskManager(equity=10_000, baseline=base)
    for i in range(29):
        m.record_close(-0.5, WED + dt.timedelta(days=i))
    assert m.killed is None  # needs 30 live trades
    m.record_close(-0.5, WED + dt.timedelta(days=30))
    assert m.killed and m.killed.startswith("divergence: live mean R")
    m2 = risk.RiskManager(equity=10_000, baseline=base)
    for _ in range(30):
        m2.record_slippage(0.5)  # 0.5 > 2 x 0.2
    assert m2.killed and "slippage" in m2.killed
    m3 = risk.RiskManager(equity=10_000, baseline=base)
    for _ in range(30):
        m3.record_close(0.3, WED, live=False)  # backtest/paper history feeds sizing, not divergence
    assert m3.killed is None and not m3.live_R


def test_non_positive_edge_blocks_with_reason():
    m = risk.RiskManager(equity=10_000, closed_R=[-1.0] * 20 + [1.0] * 15)
    d = gate(m)
    assert not d.allowed and "non_positive_edge_estimate" in d.reasons


def test_news_blackout_blocks_entries_using_news_features():
    import polars as pl

    from tcn_alpha.data import news

    ev = pl.DataFrame({"ts": [dt.datetime(2026, 12, 4, 13, 30, tzinfo=UTC)], "event": ["NFP"], "scheduled": [True]}).with_columns(
        pl.col("ts").cast(pl.Datetime("us", "UTC")))
    m = risk.RiskManager(equity=10_000)
    for t, blocked in ((dt.datetime(2026, 12, 4, 13, 20, tzinfo=UTC), True), (dt.datetime(2026, 12, 4, 12, 0, tzinfo=UTC), False)):
        flag = news.features(pl.Series([t]).cast(pl.Datetime("us", "UTC")), ev)["in_blackout"].item()
        d = m.check_entry("EUR_USD", 1.1, 1.098, t, {}, in_news_blackout=flag)
        assert d.allowed is not blocked
