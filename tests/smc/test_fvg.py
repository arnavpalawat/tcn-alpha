import math

import pytest

from tcn_alpha.smc.core import run_detector
from tcn_alpha.smc.displacement import Displacement
from tcn_alpha.smc.fvg import FVG
from tcn_alpha.smc.testing import assert_detector_contract, fold_state, make_bars, random_bars

BASE = [(1.1000, 1.1005, 1.0995, 1.1000)] * 14  # TR .0010 every bar -> ATR(14) = .0010; last bar is candle t-2 (high 1.1005, low 1.0995)
BULL = [(1.1000, 1.1030, 1.1000, 1.1028),   # bar 14 middle candle
        (1.1028, 1.1040, 1.1015, 1.1035)]   # bar 15 candle 3: low 1.1015 > 1.1005 -> zone [1.1005, 1.1015], height .0010
BEAR = [(1.1000, 1.1000, 1.0970, 1.0972),   # middle
        (1.0972, 1.0985, 1.0960, 1.0965)]   # candle 3: high 1.0985 < 1.0995 -> zone [1.0985, 1.0995]
# NB: BASE's last bar is index 13 (t-2), BULL[0] index 14 (t-1), BULL[1] index 15 (t = known_at).
LOOSE = dict(spread_min_periods=1)
SP = 0.0001  # default make_bars spread: ask = mid + 5e-5, bid = mid - 5e-5


def run(extra, spread=SP, **kw):
    return run_detector(FVG("M5", **{**LOOSE, **kw}), make_bars(BASE + extra, spread=spread))


def ev(r):
    return list(r.events.iter_rows(named=True))


def ups(r):
    return [(u.event_id, u.known_at, dict(u.changes)) for s in r.steps for u in s.state_updates]


def test_bull_fixture_known_at_is_candle_3_not_middle():
    r = run(BULL)
    (e,) = ev(r)
    ts = make_bars(BASE + BULL)["ts_close"]
    assert e["direction"] == 1 and e["type"] == "fvg"
    assert e["bottom"] == 1.1005 and e["top"] == 1.1015
    assert e["known_at"] == ts[15] and e["anchor_at"] == ts[14]  # known_at = candle 3; anchor = middle candle
    assert not r.steps[14].events  # nothing at the middle candle
    assert r.features["fvg_new"].to_list()[14:] == [0, 1]


def test_bear_fixture():
    r = run(BEAR)
    (e,) = ev(r)
    ts = make_bars(BASE + BEAR)["ts_close"]
    assert e["direction"] == -1 and e["bottom"] == 1.0985 and e["top"] == 1.0995
    assert e["known_at"] == ts[15] and e["anchor_at"] == ts[14]
    assert r.features.row(15, named=True)["fvg_new_dir"] == -1


def test_no_gap_when_wicks_overlap():
    assert not ev(run([BULL[0], (1.1028, 1.1040, 1.1005, 1.1035)]))  # low == high[t-2]: strict inequality


def test_size_filter_atr_and_spread_multiple():
    small = [BULL[0], (1.1028, 1.1040, 1.10052, 1.1035)]  # height .00002
    assert not ev(run(small))
    assert not ev(run(BULL, k=1.0))  # ATR[t-1] ~ .001143 > height .0010 (k*ATR rejection)
    assert not ev(run(BULL, k=0.9))  # .9 * .001143 = .001029 > .0010
    # spread multiple: height .0010 < q*spread = 3*.0004 = .0012 -> rejected; q=2 (.0008) accepts
    assert not ev(run(BULL, spread=0.0004))
    assert len(ev(run(BULL, spread=0.0004, q=2.0))) == 1
    (e,) = ev(run(BULL))
    assert json_attr(e, "size_spread") == pytest.approx(10.0)


def test_size_filter_uses_atr_before_the_gap_bar():
    # ATR[t-1] (through the middle candle) = .001143; ATR[t] (incl. the gap bar) = .001240. k=.85 separates them:
    # .85*ATR[t-1] = .000971 <= height .0010 < .85*ATR[t] = .001054, so only the ATR[t-1] reading accepts.
    (e,) = ev(run(BULL, k=0.85))
    assert json_attr(e, "atr") == pytest.approx(0.001 + (0.003 - 0.001) / 14, rel=1e-3)
    assert json_attr(e, "size_atr") == pytest.approx(0.0010 / json_attr(e, "atr"))


def json_attr(e, key):
    import json
    return json.loads(e["attrs"])[key]


def test_default_spread_window_warms_up():
    r = run_detector(FVG("M5"), make_bars(BASE + BULL))  # default spread_min_periods=50 > 16 bars
    assert r.events.height == 0


def test_bull_wick_touch_half_fill_use_ask():
    # ask = mid + 5e-5. zone [1.1005, 1.1015], CE 1.1010
    r = run(BULL + [
        (1.1030, 1.1032, 1.1017, 1.1030),  # ask_l 1.10175 above zone: nothing
        (1.1030, 1.1031, 1.1012, 1.1028),  # ask_l 1.10125 -> touched, pen .25 (wick; close stays outside)
        (1.1028, 1.1030, 1.1009, 1.1027),  # ask_l 1.10095 <= CE -> half
        (1.1027, 1.1030, 1.1004, 1.1020),  # ask_l 1.10045 <= bottom -> filled (wick), close back above
    ])
    (e,) = ev(r)
    u = ups(r)
    ts = make_bars(BASE + BULL + [(0,) * 4] * 4)["ts_close"]
    assert [x[1] for x in u] == [ts[17], ts[18], ts[19]]
    assert u[0][2] == {"touched_at": ts[17], "penetration": pytest.approx(0.25)}
    assert u[1][2] == {"half_at": ts[18]}
    assert u[2][2] == {"filled_at": ts[19], "wick_broken_at": ts[19]}
    assert "invalidated_at" not in u[2][2] and "ended_at" not in u[2][2]  # wick fill does not end tracking


def test_close_invalidation_needs_mid_close_through_far_edge():
    wick_only = BULL + [(1.1028, 1.1030, 1.1000, 1.1012)]  # wick through, close back inside/above
    assert "invalidated_at" not in ups(run(wick_only))[-1][2]
    through = BULL + [(1.1028, 1.1030, 1.1000, 1.1002)]  # mid_c 1.1002 < 1.1005
    last = ups(run(through))[-1][2]
    assert last["ended_at"] == last["invalidated_at"] == last["filled_at"]  # fill and close-through on one bar
    assert last["touched_at"] == last["half_at"]


def test_invalidation_exact_far_edge_close_bull_and_bear():
    # mid close exactly ON the far edge is not through it (strict); one tick beyond is
    on = ups(run(BULL + [(1.1028, 1.1030, 1.1000, 1.1005)]))[-1][2]  # bottom = mid_h[13] = 1.1005
    assert "filled_at" in on and "invalidated_at" not in on and "ended_at" not in on
    assert "invalidated_at" in ups(run(BULL + [(1.1028, 1.1030, 1.1000, 1.10049)]))[-1][2]
    on = ups(run(BEAR + [(1.0970, 1.0996, 1.0968, 1.0995)]))[-1][2]  # top = mid_l[13] = 1.0995
    assert "filled_at" in on and "invalidated_at" not in on
    assert "invalidated_at" in ups(run(BEAR + [(1.0970, 1.0996, 1.0968, 1.09951)]))[-1][2]


def test_tracking_continues_after_wick_fill_until_mid_close_through():
    # the r2 scenario: wick fill on bar 16, close through on bar 17 -> invalidated_at at 17, then silence
    extra = BULL + [(1.1027, 1.1030, 1.1004, 1.1020), (1.1020, 1.1021, 1.0990, 1.0995), (1.0995, 1.1000, 1.0990, 1.0990)]
    r = run(extra)
    ts = make_bars(BASE + extra)["ts_close"]
    u = ups(r)
    assert [x[1] for x in u] == [ts[16], ts[17]]
    assert u[0][2]["filled_at"] == ts[16] and "ended_at" not in u[0][2]
    assert u[1][2] == {"invalidated_at": ts[17], "ended_at": ts[17]}
    act = r.features["fvg_active_bull"].to_list()
    assert act[15:] == [1, 1, 0, 0]  # a wick-filled gap is still active; invalidated is not
    # a second wick fill later does not re-emit filled_at/wick_broken_at
    again = BULL + [(1.1027, 1.1030, 1.1004, 1.1020), (1.1020, 1.1030, 1.1003, 1.1020)]
    assert len(ups(run(again))) == 1


def test_invalidation_uses_mid_close_not_bid_ask_close():
    # bull: mid_c 1.10052 >= bottom 1.1005 but ask_c 1.10047 < bottom -> NOT invalidated (spread .0001)
    assert "invalidated_at" not in ups(run(BULL + [(1.1028, 1.1030, 1.1000, 1.10052)]))[-1][2]
    # mid_c 1.10048 < bottom but ask_c 1.10053 > bottom -> invalidated
    assert "invalidated_at" in ups(run(BULL + [(1.1028, 1.1030, 1.1000, 1.10048)]))[-1][2]
    # bear: mid_c 1.09948 <= top 1.0995 but bid_c 1.09943 -> no; mid_c 1.09952 > top (bid_c 1.09947 < top) -> yes
    assert "invalidated_at" not in ups(run(BEAR + [(1.0970, 1.0996, 1.0968, 1.09948)]))[-1][2]
    assert "invalidated_at" in ups(run(BEAR + [(1.0970, 1.0996, 1.0968, 1.09952)]))[-1][2]


def test_exact_boundary_touch_half_fill_with_zero_spread():
    # spread 0 -> ask_l == mid_l exactly. zone [1.1005, 1.1015]; CE from the event
    (e,) = ev(run(BULL, spread=0.0))
    top, bot, ce = e["top"], e["bottom"], json_attr(e, "ce")
    nxt = lambda x: math.nextafter(x, math.inf)

    def bar(low):
        return [(1.1030, 1.1031, low, 1.1029)]

    assert "touched_at" in ups(run(BULL + bar(top), spread=0.0))[0][2]  # wick == top: enters
    assert not ups(run(BULL + bar(nxt(top)), spread=0.0))
    u = ups(run(BULL + bar(ce), spread=0.0))[0][2]
    assert "half_at" in u and u["penetration"] == pytest.approx(0.5)  # wick == CE: half
    u = ups(run(BULL + bar(nxt(ce)), spread=0.0))[0][2]
    assert "half_at" not in u and "touched_at" in u
    u = ups(run(BULL + bar(bot), spread=0.0))[0][2]
    assert "filled_at" in u and "wick_broken_at" not in u  # wick == far edge: filled, not strictly broken
    assert "filled_at" not in ups(run(BULL + bar(nxt(bot)), spread=0.0))[0][2]
    assert "wick_broken_at" in ups(run(BULL + bar(math.nextafter(bot, -math.inf)), spread=0.0))[0][2]


def test_mid_touches_zone_but_ask_does_not():
    # mid_l 1.10148 is inside the zone (<1.1015) but ask_l 1.10153 is not: executable side decides
    r = run(BULL + [(1.1030, 1.1031, 1.10148, 1.1029)])
    assert not ups(r)
    assert r.features["fvg_nearest_pen"][16] == 0.0
    r2 = run(BULL + [(1.1030, 1.1031, 1.10143, 1.1029)])  # ask_l 1.10148: now touched
    assert "touched_at" in ups(r2)[0][2]


def test_bear_uses_bid_and_wick_touch_mid_close_invalidation():
    # bid = mid - 5e-5; zone [1.0985, 1.0995], CE 1.0990
    assert not ups(run(BEAR + [(1.0970, 1.09852, 1.0968, 1.0969)]))  # mid_h in zone, bid_h 1.09847 below 1.0985
    r = run(BEAR + [(1.0970, 1.09865, 1.0968, 1.0969),   # bid_h 1.09860 -> touched pen .1
                    (1.0970, 1.0996, 1.0968, 1.0990)])   # bid_h 1.0995 >= top -> filled; bid_c 1.09895 inside: no invalidation
    u = ups(r)
    assert u[0][2]["penetration"] == pytest.approx(0.1)
    assert "filled_at" in u[1][2] and "invalidated_at" not in u[1][2] and "ended_at" not in u[1][2]
    r2 = run(BEAR + [(1.0970, 1.0996, 1.0968, 1.1000)])  # mid_c 1.1000 > top
    assert "invalidated_at" in ups(r2)[0][2]


def test_folded_state_order_and_quiet_when_unchanged():
    extra = [(1.1030, 1.1031, 1.1012, 1.1028), (1.1028, 1.1030, 1.1013, 1.1027),  # 2nd bar changes nothing
             (1.1027, 1.1030, 1.1009, 1.1027), (1.1027, 1.1030, 1.1004, 1.1020), (1.1020, 1.1030, 1.1000, 1.1000)]
    r = run(BULL + extra)
    assert len(ups(r)) == 4  # touched, half, filled, invalidated; none for the unchanged bar or after ended
    (event,) = r.steps[15].events
    allu = [u for s in r.steps for u in s.state_updates]
    ts = make_bars(BASE + BULL + extra)["ts_close"]
    assert fold_state(event, allu, ts[15]) == {}
    assert set(fold_state(event, allu, ts[16])) == {"touched_at", "penetration"}
    final = fold_state(event, allu, ts[-1])
    assert final["touched_at"] < final["half_at"] < final["filled_at"] < final["invalidated_at"] == final["ended_at"]
    assert fold_state(event, allu, ts[16]) == fold_state(event, allu[:1], ts[-1])  # as_of ignores later updates


def test_features_nearest_gap():
    r = run(BULL + [(1.1030, 1.1031, 1.1012, 1.1028), (1.1028, 1.1030, 1.1016, 1.1020)])
    f = r.features.rows(named=True)
    assert f[14]["fvg_active_bull"] == 0 and math.isnan(f[14]["fvg_nearest_dist_atr"])
    atr = f[15]["fvg_nearest_size_atr"]
    assert f[15]["fvg_active_bull"] == 1 and f[15]["fvg_nearest_age"] == 0 and f[15]["fvg_nearest_dir"] == 1
    assert f[15]["fvg_nearest_size_spread"] == pytest.approx(10.0) and 0.7 < atr < 0.9
    assert f[15]["fvg_nearest_dist_atr"] > 0  # mid close 1.1035 above the zone
    assert f[16]["fvg_nearest_pen"] == pytest.approx(0.25) and f[16]["fvg_nearest_age"] == 1
    assert f[17]["fvg_nearest_pen"] == pytest.approx(0.25) and f[17]["fvg_nearest_age"] == 2  # running max, not last bar
    assert f[17]["fvg_new"] == 0
    assert set(f[0]) == set(f[15])


def test_gaps_are_never_merged_and_cap_is_enforced():
    stairs = [(1.10 + 0.002 * i, 1.10 + 0.002 * i + 0.0005, 1.10 + 0.002 * i - 0.0005, 1.10 + 0.002 * i + 0.0003) for i in range(8)]
    r = run_detector(FVG("M5", atr_n=2, spread_min_periods=1, max_active=2), make_bars(stairs))
    assert r.events.height == 6  # one event per candle 3 (bars 2..7)
    assert r.features["fvg_active_bull"].to_list()[-1] == 2
    untracked = [u for s in r.steps for u in s.state_updates if "untracked_at" in u.changes]
    assert len(untracked) == 4
    assert r.events["top"].is_unique().all()
    r2 = run_detector(FVG("M5", atr_n=2, spread_min_periods=1, max_active=20), make_bars(stairs))
    assert r2.events.equals(r.events)  # cap never alters what was emitted


def test_hook_adapter_for_displacement():
    hook = FVG("M5", **LOOSE).as_hook(window=3)
    bars = make_bars(BASE + BULL + [(1.1035, 1.1041, 1.1025, 1.1035)] * 4)
    flags = [hook(b) for b in bars.iter_rows(named=True)]
    assert flags == [False] * 15 + [True, True, True, False, False]
    d = Displacement("M5", fvg_hook=FVG("M5", **LOOSE).as_hook(3))
    moves = run_detector(d, bars).features["disp_move"].to_list()
    assert moves[15:18] == [1, 1, 1] and moves[18:] == [0, 0]  # hook keeps disp_move on for j=3 bars after the gap


def test_contract_on_random_bars():
    bars = random_bars(400, seed=3)
    f = lambda: FVG("M5", k=0.05, q=1.0, atr_n=14, spread_min_periods=5, max_active=5)
    assert_detector_contract(f, bars)
    r = run_detector(f(), bars)
    assert r.events.height > 5 and r.state_updates.height > 0
