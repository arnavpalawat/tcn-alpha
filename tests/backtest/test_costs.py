"""P2.1 cost model tests. Synthetic profiles and timestamps only; never the real data dir."""

import datetime as dt

import polars as pl
import pytest

from tcn_alpha.backtest import costs
from tcn_alpha.backtest.costs import CostModel, SlippageParams
from tcn_alpha.data import splits

UTC = dt.timezone.utc


def at(y, mo, d, h, mi=0):
    return dt.datetime(y, mo, d, h, mi, tzinfo=UTC)


def profile(rows):
    """rows: (regime, utc_minute, median)."""
    r, m, v = zip(*rows)
    return pl.DataFrame({"regime": list(r), "utc_minute": list(m), "median": list(v)},
                        schema_overrides={"utc_minute": pl.Int32})


def events(rows):
    """rows: (utc datetime, scheduled)."""
    return pl.DataFrame({"ts": [t for t, _ in rows], "scheduled": [s for _, s in rows]}).with_columns(
        pl.col("ts").cast(pl.Datetime("us", "UTC")))


MIN_1330 = 13 * 60 + 30
SUMMER = at(2024, 7, 10, 13, 30)   # Wed, US+EU DST
WINTER = at(2024, 1, 10, 13, 30)   # Wed, neither
MIXED = at(2024, 3, 18, 13, 30)    # US switched Mar 10, EU on Mar 31
BASE_PROFILE = profile([("summer", MIN_1330, 0.8), ("winter", MIN_1330, 1.2), ("mixed", MIN_1330, 1.0)])


def test_spread_reads_right_regime_minute_in_price_units():
    m = CostModel.from_profile(BASE_PROFILE)
    assert m.spread(SUMMER) == pytest.approx(0.8e-4)
    assert m.spread(WINTER) == pytest.approx(1.2e-4)
    assert m.spread(MIXED) == pytest.approx(1.0e-4)


def test_spread_is_tz_aware_and_rejects_naive():
    m = CostModel.from_profile(BASE_PROFILE)
    ny = SUMMER.astimezone(costs.NY)  # same instant, different tz: same answer
    assert m.spread(ny) == m.spread(SUMMER)
    with pytest.raises(ValueError):
        m.spread(dt.datetime(2024, 7, 10, 13, 30))


def test_dst_flip_uses_utc_minute_with_regime_switch():
    # same NY wall-clock 09:30 is a different UTC minute in each regime
    prof = profile([("summer", 13 * 60 + 30, 0.7), ("winter", 14 * 60 + 30, 1.3)])
    m = CostModel.from_profile(prof)
    ny_open_summer = dt.datetime(2024, 7, 10, 9, 30, tzinfo=costs.NY)
    ny_open_winter = dt.datetime(2024, 1, 10, 9, 30, tzinfo=costs.NY)
    assert m.spread_pips(ny_open_summer) == 0.7
    assert m.spread_pips(ny_open_winter) == 1.3


def test_missing_minute_falls_back_to_widest_regime_at_that_minute():
    m = CostModel.from_profile(profile([("summer", MIN_1330, 0.8), ("winter", MIN_1330, 1.2)]))
    assert m.spread_pips(MIXED) == 1.2  # no mixed row: widest of the others


def test_missing_minute_everywhere_falls_back_to_global_max():
    m = CostModel.from_profile(profile([("summer", MIN_1330, 0.8), ("winter", 60, 2.5)]))
    assert m.spread_pips(at(2024, 7, 10, 3, 17)) == 2.5


def test_pip_size_per_instrument():
    prof = profile([("summer", MIN_1330, 1.0)])
    eur = CostModel.from_profile(prof, "EUR_USD")
    jpy = CostModel.from_profile(prof, "USD_JPY")
    assert (eur.pip, CostModel.from_profile(prof, "EURUSD").pip, jpy.pip) == (0.0001, 0.0001, 0.01)
    assert eur.spread(SUMMER) == pytest.approx(1e-4)
    assert jpy.spread(SUMMER) == pytest.approx(1e-2)


def test_limit_orders_get_zero_slippage_even_in_news_and_rollover():
    m = CostModel.from_profile(BASE_PROFILE, events=events([(at(2024, 7, 10, 13, 30), True)]))
    assert m.slippage(SUMMER, 1, "limit") == 0.0
    assert m.slippage(at(2024, 7, 10, 21, 0), -1, "limit") == 0.0


def test_base_stop_and_validation():
    m = CostModel.from_profile(BASE_PROFILE)
    t = at(2024, 7, 10, 14, 0)  # 10:00 NY, liquid, no news, not rollover
    assert m.slippage(t, 1, "market") == pytest.approx(0.1e-4)
    assert m.slippage(t, -1, "stop") == pytest.approx(0.2e-4)
    with pytest.raises(ValueError):
        m.slippage(t, 0, "market")
    with pytest.raises(ValueError):
        m.slippage(t, 1, "iceberg")


def test_news_multiplier_and_causality():
    sched = at(2024, 7, 10, 12, 30)
    m = CostModel.from_profile(BASE_PROFILE, events=events([(sched, True)]))
    base = 0.1e-4
    assert m.slippage(at(2024, 7, 10, 12, 40), 1, "market") == pytest.approx(3 * base)  # after
    assert m.slippage(at(2024, 7, 10, 12, 20), 1, "market") == pytest.approx(3 * base)  # scheduled: before
    assert m.slippage(at(2024, 7, 10, 13, 10), 1, "market") == pytest.approx(base)      # window over
    unsched = CostModel.from_profile(BASE_PROFILE, events=events([(sched, False)]))
    assert unsched.slippage(at(2024, 7, 10, 12, 20), 1, "market") == pytest.approx(base)  # unknowable ahead
    assert unsched.slippage(at(2024, 7, 10, 12, 40), 1, "market") == pytest.approx(3 * base)


def test_rollover_multiplier_in_both_dst_regimes():
    m = CostModel.from_profile(BASE_PROFILE, slippage_params=SlippageParams(off_session_mult=1.0))  # isolate rollover
    for t_roll, t_calm in ((at(2024, 7, 10, 21, 0), at(2024, 7, 10, 21, 30)),   # 17:00 NY summer
                           (at(2024, 1, 10, 22, 0), at(2024, 1, 10, 22, 30))):  # 17:00 NY winter
        assert m.in_rollover(t_roll) and not m.in_rollover(t_calm)
        assert m.slippage(t_roll, 1, "market") == pytest.approx(5 * 0.1e-4)
        assert m.slippage(t_calm, 1, "market") == pytest.approx(0.1e-4)


def test_off_session_and_weekend_and_multipliers_compound():
    m = CostModel.from_profile(BASE_PROFILE)
    assert m.is_off_session(at(2024, 7, 10, 2, 0))        # 22:00 NY Tue, asian hours
    assert not m.is_off_session(at(2024, 7, 10, 14, 0))
    assert m.is_off_session(at(2024, 7, 13, 14, 0))       # Saturday
    assert m.slippage(at(2024, 7, 10, 2, 0), 1, "stop") == pytest.approx(0.1e-4 * 2.0 * 2.0)


def test_commission_default_zero_and_parameterised():
    assert CostModel.from_profile(BASE_PROFILE).commission(100_000) == 0.0
    m = CostModel.from_profile(BASE_PROFILE, commission_per_million=35.0)
    assert m.commission(-200_000) == pytest.approx(7.0)
    # 100k units: 3.5 per fill, 7 round trip; 1 pip on 100k EURUSD = 10 -> 0.7 pip (matches research §6a)
    assert m.commission_pips() == pytest.approx(0.7)


def test_round_trip_pips():
    m = CostModel.from_profile(BASE_PROFILE, commission_per_million=35.0)
    t = at(2024, 7, 10, 13, 30)  # liquid, no news
    assert m.round_trip_pips(t) == pytest.approx(0.8 + 2 * 0.1 + 0.7)


def test_breakeven_winrate_spec_example():
    assert costs.breakeven_winrate(0.6, 5) == pytest.approx(0.56)
    assert costs.breakeven_winrate(0.6, 3) == pytest.approx(0.60)
    assert costs.breakeven_winrate(0.0, 5, rr=2.0) == pytest.approx(1 / 3)
    for bad in ((0.6, 0), (0.6, 5, 0), (-1, 5)):
        with pytest.raises(ValueError):
            costs.breakeven_winrate(*bad)


def test_scalping_cost_gate():
    ok = costs.scalping_cost_gate(2.5, 1.0)
    assert ok.passed and ok.ratio == 2.5
    assert not costs.scalping_cost_gate(1.5, 1.0).passed
    assert costs.scalping_cost_gate(1.5, 1.0, min_ratio=1.0).passed
    with pytest.raises(ValueError):
        costs.scalping_cost_gate(1.0, 0.0)


def test_from_data_root_loads_dev_profile_from_tmp(tmp_path):
    from tcn_alpha.data import spreads
    path = spreads.profile_path(tmp_path, "EUR_USD", splits.SPLIT.dev_start, splits.SPLIT.dev_end)
    path.parent.mkdir(parents=True)
    BASE_PROFILE.write_parquet(path)
    m = CostModel.from_data_root(tmp_path, "EUR_USD", events=events([]))
    assert m.spread(SUMMER) == pytest.approx(0.8e-4)


def test_profile_validation():
    with pytest.raises(ValueError):
        CostModel.from_profile(pl.DataFrame({"regime": ["summer"], "utc_minute": [1]}))
