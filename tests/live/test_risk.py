import math

import pytest

from tcn_alpha.live import risk

CFG = risk.RiskConfig()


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
