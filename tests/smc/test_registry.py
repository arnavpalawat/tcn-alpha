import datetime as dt
import math
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from tcn_alpha.smc.core import run_detector
from tcn_alpha.smc.registry import GROUPS, LevelRegistry
from tcn_alpha.smc.swings import SwingPivots
from tcn_alpha.smc.testing import assert_detector_contract, make_bars, random_bars

NY = ZoneInfo("America/New_York")
PIP = 0.0001


def ny(y, m, d, hh, mm=0):
    return dt.datetime(y, m, d, hh, mm, tzinfo=NY).astimezone(dt.timezone.utc)


def day_bars(dates, spike_hour=None):
    """16:35-17:00 NY (M5 closes; no post-close bars, as in real FX data) on each (y, m, d); flat mid 1.10 except an optional high spike bar."""
    frames = []
    for i, (y, m, d) in enumerate(dates):
        frames.append(make_bars([(1.10, 1.1005, 1.0995, 1.10)] * 6, start=ny(y, m, d, 16, 35)))
    return pl.concat(frames)


def evs(res, level_type):
    return [e for s in res.steps for e in s.events if e.attrs["level_type"] == level_type]


def reg(**kw):
    return LevelRegistry("M5", **kw)


# ---------------------------------------------------------------- contract / T5
def swing_events(bars):
    return [e for s in run_detector(SwingPivots("M5"), bars).steps for e in s.events]


def test_contract_plain():
    assert_detector_contract(lambda: reg(), n_trials=8)


def test_contract_with_swing_list():
    assert_detector_contract(lambda bars: reg(swings=swing_events(bars)), n_trials=8)


def test_t5_levels_never_change():
    bars = random_bars(400, seed=3)
    d = reg()
    first, seen_updates = {}, 0
    for bar in bars.iter_rows(named=True):
        step = d.update(bar)
        for e in step.events:
            assert e.event_id not in first
            first[e.event_id] = (e.known_at, e.price, e.attrs["side"], dict(e.state))
        seen_updates += len(step.state_updates)
        for lv in d.levels():
            e = lv["event"]
            assert first[e.event_id] == (e.known_at, e.price, e.attrs["side"], dict(e.state))  # initial state intact
    assert len(first) > 20 and seen_updates > 0
    assert {l["event"].event_id for l in d.levels()} == set(first)


# ---------------------------------------------------------------- period levels
def test_pdh_only_at_fx_day_close_across_dst():
    dates = [(2024, 3, 6), (2024, 3, 7), (2024, 3, 8), (2024, 3, 11), (2024, 3, 12)]  # DST starts Sun Mar 10
    res = run_detector(reg(), day_bars(dates))
    pdh = evs(res, "pdh")
    got = sorted(e.known_at for e in pdh)
    assert got == [ny(2024, 3, 7, 17), ny(2024, 3, 8, 17), ny(2024, 3, 11, 17), ny(2024, 3, 12, 17)]
    assert got[1] == dt.datetime(2024, 3, 8, 22, tzinfo=dt.timezone.utc)  # EST
    assert got[3] == dt.datetime(2024, 3, 12, 21, tzinfo=dt.timezone.utc)  # EDT
    assert all(e.attrs["late"] is False and e.attrs["side"] == "BSL" and e.price == 1.1005 for e in pdh)
    times = {e.known_at for e in pdh}
    for t, f in zip(res.features["ts_close"], res.steps):  # nothing at any other bar
        if t not in times:
            assert not [e for e in f.events if e.attrs["level_type"] in ("pdh", "pdl")]
    assert len(evs(res, "pdl")) == 4  # first (partial) day dropped


def test_pdh_uses_only_completed_day_high():
    ohlc = [(1.10, 1.1005, 1.0995, 1.10)] * 6
    ohlc[3] = (1.10, 1.1040, 1.0995, 1.10)  # spike at bar 3 (16:50 NY) on the 2nd day
    bars = pl.concat([make_bars(ohlc, start=ny(2024, 1, 9, 16, 35)), make_bars(ohlc, start=ny(2024, 1, 10, 16, 35))])
    res = run_detector(reg(), bars)
    (e,) = evs(res, "pdh")
    assert e.price == 1.1040 and e.known_at == ny(2024, 1, 10, 17) and e.anchor_at == ny(2024, 1, 10, 16, 50)


def test_pwh_at_friday_close_and_pmh_at_month_end():
    dates = [(2024, 3, 1), (2024, 3, 4), (2024, 3, 5), (2024, 3, 6), (2024, 3, 7), (2024, 3, 8)]
    res = run_detector(reg(), day_bars(dates))
    assert [e.known_at for e in evs(res, "pwh")] == [ny(2024, 3, 8, 17)]
    dates = [(2024, 2, 29), (2024, 3, 28), (2024, 3, 29), (2024, 4, 1)]  # Mar 29 Fri = last FX day of March
    res = run_detector(reg(), day_bars(dates))
    assert [e.known_at for e in evs(res, "pmh")] == [ny(2024, 3, 29, 17)]


def test_session_levels_and_running():
    # one hour of M5 bars ending 05:00 NY London close, plus bars before
    start = ny(2024, 1, 10, 1, 5)
    pre = make_bars([(1.10, 1.1005, 1.0995, 1.10)] * 12, start=start)  # 01:05..02:00 (before London)
    bars = pl.concat([pre, make_bars([(1.10, 1.1005 + 0.0001 * i, 1.0995, 1.10) for i in range(36)], start=ny(2024, 1, 10, 2, 5))])
    res = run_detector(reg(), bars)
    (hi,) = evs(res, "london_high")
    assert hi.known_at == ny(2024, 1, 10, 5) and math.isclose(hi.price, 1.1005 + 0.0035)
    f = res.features
    assert f["reg_london_running_high"][11] != f["reg_london_running_high"][11]  # NaN before session
    assert math.isclose(f["reg_london_running_high"][12], 1.1005)  # first in-session bar (02:05)
    assert math.isclose(f["reg_london_running_high"][14], 1.1007)


# ---------------------------------------------------------------- breach side
def breach_run(mod, side_col):
    base = [(1.1040, 1.1042, 1.1038, 1.1040)] * 3
    bars = make_bars(base + [(1.1040, 1.1042, 1.1038, 1.1040)], spread=SP)
    bars = bars.with_columns(**{c: pl.when(pl.int_range(pl.len()) == 3).then(v).otherwise(pl.col(c)) for c, v in mod.items()})
    res = run_detector(reg(), bars)
    return res


SP = 0.0001  # eps = spread + 0.2 pip = 0.00012 (ATR warm-up)
L_BSL, L_SSL = 1.1050, 1.1000


def swept(res, price):
    ids = {e.event_id for s in res.steps for e in s.events if e.attrs["level_type"] == "round" and e.price == price}
    return any(u.event_id in ids for s in res.steps for u in s.state_updates)


def test_bsl_breach_uses_ask_high_only():
    # ask_h = L + 0.00011 < eps -> no breach; ask_h = L + 0.00013 -> breach (mid_h / bid_h irrelevant)
    assert not swept(breach_run({"ask_h": L_BSL + 0.00011}, "ask_h"), L_BSL)
    assert swept(breach_run({"ask_h": L_BSL + 0.00013}, "ask_h"), L_BSL)
    # mid and bid way above, ask not: no breach (ask_h column is what counts)
    r = breach_run({"mid_h": 1.1070, "bid_h": 1.1070, "ask_h": 1.1050}, "ask_h")
    assert not swept(r, L_BSL)
    # mid crosses the level slightly, ask side still inside eps: not a breach
    r = breach_run({"mid_h": 1.10505, "ask_h": 1.10505 + SP / 2}, "ask_h")  # ask_h = L + 0.0001 < L + eps
    assert not swept(r, L_BSL)


def test_ssl_breach_uses_bid_low_only():
    assert not swept(breach_run({"bid_l": L_SSL - 0.00011}, "bid_l"), L_SSL)
    assert swept(breach_run({"bid_l": L_SSL - 0.00013}, "bid_l"), L_SSL)
    r = breach_run({"mid_l": 1.0980, "ask_l": 1.0980, "bid_l": 1.1000}, "bid_l")
    assert not swept(r, L_SSL)


def test_breach_update_shape_and_not_on_creation_bar():
    res = breach_run({"ask_h": 1.1060}, "ask_h")
    ups = [u for s in res.steps for u in s.state_updates]
    assert [u.known_at for u in ups if u.event_id.endswith(":221")] == [res.features["ts_close"][3]]
    u = next(u for u in ups if u.event_id.endswith(":221"))
    assert u.changes["swept_kind"] == "breach" and u.changes["swept_at"] == u.known_at
    # created at bar 0, so a level created on a bar is never breached by that bar
    bars = make_bars([(1.1040, 1.1060, 1.1038, 1.1040)])
    assert not [u for s in run_detector(reg(), bars).steps for u in s.state_updates if u.event_id.endswith(":221")]


# ---------------------------------------------------------------- hand-checked features
def flat(n, mid=1.1032, half=0.0005):
    return make_bars([(mid, mid + half, mid - half, mid)] * n)


def test_distance_features_hand_checked():
    f = run_detector(reg(), flat(16)).features.row(15, named=True)  # TR = .0010 -> ATR[t-1] = .0010
    assert math.isclose(f["reg_round_bsl_dist_pips"], 18, abs_tol=1e-6)  # 1.1050 - 1.1032
    assert math.isclose(f["reg_round_ssl_dist_pips"], -32, abs_tol=1e-6)  # 1.1000 - 1.1032
    assert math.isclose(f["reg_round_bsl_dist_atr"], 1.8, abs_tol=1e-6)
    assert math.isclose(f["reg_bsl_dist_pips"], 18, abs_tol=1e-6) and f["reg_bsl_age"] == 15
    assert math.isclose(f["reg_dist_00_pips"], -32, abs_tol=1e-6) and math.isclose(f["reg_dist_50_pips"], 18, abs_tol=1e-6)
    assert math.isclose(f["reg_dist_50_atr"], 1.8, abs_tol=1e-6)
    assert f["reg_n_within_1atr"] == 0
    assert math.isnan(f["reg_pd_bsl_dist_pips"])
    assert set(f) >= {f"reg_{g}_{s}_dist_{u}" for g in GROUPS for s in ("bsl", "ssl") for u in ("pips", "atr")}
    f = run_detector(reg(), flat(16, half=0.0010)).features.row(15, named=True)  # ATR .0020 -> 1.1050 within range
    assert f["reg_n_within_1atr"] >= 1
    assert math.isnan(run_detector(reg(), flat(5)).features["reg_bsl_dist_atr"][4])  # ATR warm-up


def test_crossed_round_within_m():
    ohlc = [(1.0995, 1.0996, 1.0994, 1.0995), (1.0995, 1.1006, 1.0994, 1.1005)] + [(1.1005, 1.1006, 1.1004, 1.1005)] * 4
    f = run_detector(reg(cross_m=3), make_bars(ohlc)).features
    assert f["reg_crossed_round_m"].to_list() == [0, 1, 1, 1, 0, 0]
    assert f["reg_bars_since_round_cross"][3] == 2 and math.isnan(f["reg_bars_since_round_cross"][0])


def test_round_attrs_and_placebo():
    res = run_detector(reg(), flat(2))
    r = {e.price: e for s in res.steps for e in s.events if e.attrs["level_type"] == "round"}
    assert r[1.1000].attrs["is_00"] and not r[1.1050].attrs["is_00"]
    assert math.isclose(r[1.1050].attrs["stop_zone_near"], 1.1055) and math.isclose(r[1.1000].attrs["stop_zone_far"], 1.0990)
    pl_ = evs(res, "placebo")
    assert pl_ and all(e.attrs["placebo"] and e.attrs["group"] == "placebo" for e in pl_)
    assert all(math.isclose(((e.price - 0.0005) / 0.0017) % 1, 0, abs_tol=1e-6) or math.isclose(((e.price - 0.0005) / 0.0017) % 1, 1, abs_tol=1e-6) for e in pl_)


def test_swing_instance_matches_list():
    bars = random_bars(300, seed=5)
    sp = SwingPivots("M5")
    sp.update_many(bars)  # instance already far ahead: registry must still release pivots at their own known bar
    a = run_detector(reg(swings=sp), bars)
    b = run_detector(reg(swings=swing_events(bars)), bars)
    key = lambda r: sorted((e.known_at, e.price) for s in r.steps for e in s.events if e.attrs["group"] == "swing")
    assert key(a) == key(b) and len(key(a)) > 5


def test_own_swings_released_at_pivot_known_at_and_contract():
    bars = random_bars(400, seed=5)
    res = run_detector(reg(swings="own"), bars)
    got = sorted((e.known_at, e.price, e.attrs["scale"]) for s in res.steps for e in s.events if e.attrs["group"] == "swing")
    ref = sorted((e.known_at, e.price, e.attrs["scale"]) for e in swing_events(bars))  # standalone SwingPivots
    assert got == ref and len(got) > 10
    assert all(e.known_at == e.anchor_at + dt.timedelta(minutes=5 * (3 if e.attrs["scale"] == "int" else 15))
               for s in res.steps for e in s.events if e.attrs["group"] == "swing")
    assert res.features["reg_swing_bsl_dist_pips"].drop_nans().len() > 0
    assert_detector_contract(lambda: reg(swings="own"), n_trials=8)
    with pytest.raises(ValueError):
        reg(swings="nope")
