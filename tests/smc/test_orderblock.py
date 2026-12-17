"""P1.E1 order block + mitigation (spec D9). Hand-built synthetic bars only."""

import math

import polars as pl
import pytest

from tcn_alpha.smc.core import run_detector
from tcn_alpha.smc.displacement import Displacement
from tcn_alpha.smc.fvg import FVG
from tcn_alpha.smc.orderblock import OrderBlocks
from tcn_alpha.smc.testing import assert_detector_contract, fold_state, make_bars, random_bars

W = 5e-5
MID = 2.2
SP = 4e-4  # wide spread so bid/ask differ visibly from mid


def cd(o, c, w=W):
    return (o, max(o, c) + w, min(o, c) - w, c)


def mirror(rows):
    return [(MID - o, MID - l, MID - h, MID - c) for o, h, l, c in rows]


def make(rows, side=1, spread=SP, **kw):
    rows = rows if side > 0 else mirror(rows)
    d = OrderBlocks("M5", "int", atr_n=2, with_registry=kw.pop("with_registry", False),
                    structure_params={"n_int": 2, "n_ext": 40}, fvg_params={"spread_min_periods": 1, "k": 0.1, "q": 1}, **kw)
    return run_detector(d, make_bars(rows, spread=spread))


def obs(r):
    return [e for s in r.steps for e in s.events]


def ups(r, eid):
    return [u for s in r.steps for u in s.state_updates if u.event_id == eid]


# swing high pivot at idx 2 (confirmed at 4); bars 3,4,6 down-close, 5 up; break (close > 1.10305) at idx 7.
# The break bar opens ABOVE the zone (bid_l 1.10235 > top 1.10225), so the OB is born untouched; FVG-wise its gap to
# bar 5 (3e-4) is below the spread filter (4e-4), so no gap is left either.
_PRE = [cd(1.1000, 1.1005), cd(1.1005, 1.1010), cd(1.1010, 1.1030), cd(1.1030, 1.1020), cd(1.1020, 1.1015),
        cd(1.1015, 1.1022), cd(1.1022, 1.1018)]
BASE = _PRE + [cd(1.1026, 1.1040)]
BASE_NOGAP = _PRE + [cd(1.1018, 1.1040)]  # break bar opens inside the zone: it touches the OB itself
TOP, BOT = 1.1022 + W, 1.1018 - W  # OB candle idx 6 range


@pytest.mark.parametrize("side", [1, -1])
def test_ob_is_last_opposite_candle_in_window(side):
    r = make(BASE, side)
    (e,) = obs(r)
    ts = make_bars(BASE)["ts_close"].to_list()
    assert e.type == "order_block" and e.direction == side
    assert e.attrs["ob_idx"] == 6 and e.attrs["break_idx"] == 7  # last down candle (6), not the first (3)
    assert e.known_at == ts[7] and e.anchor_at == ts[6] and e.attrs["break_type"] == "bos"
    lo, hi = (BOT, TOP) if side > 0 else (MID - TOP, MID - BOT)
    assert e.bottom == pytest.approx(lo) and e.top == pytest.approx(hi)
    bt, bb = (1.1022, 1.1018) if side > 0 else (MID - 1.1018, MID - 1.1022)
    assert e.attrs["body_top"] == pytest.approx(bt) and e.attrs["body_bottom"] == pytest.approx(bb)
    assert e.attrs["height_atr"] > 0 and e.attrs["bars_back"] == 1
    assert dict(e.state) == {"touched_at": None, "mitigated_close_at": None, "invalidated_at": None, "ended_at": None}
    f = r.features
    assert f["ob_int_new"].to_list()[7] == side and f["ob_int_new"].to_list()[6] == 0


def test_window_boundaries_pivot_excluded_break_bar_excluded_prev_bar_included():
    up = [cd(1.1020, 1.1022), cd(1.1021, 1.1024), cd(1.1022, 1.1026), cd(1.1024, 1.1027)]  # bars 3..6, all up
    head = BASE[:2]
    # (a) no opposite candle anywhere in (2, 6]: nothing emitted, counted
    r = make(head + [cd(1.1010, 1.1030)] + up + [cd(1.1018, 1.1040)])
    assert obs(r) == [] and r.features["ob_int_no_candle"].to_list()[7] == 1 and r.features["ob_int_n_no_candle"].to_list()[-1] == 1
    # (b) the PIVOT bar itself is a down candle: still excluded -> nothing
    r = make(head + [cd(1.1032, 1.1030)] + up + [cd(1.1018, 1.1040)])
    assert obs(r) == []
    # (c) the BREAK bar is a down-close candle (gapped open): excluded -> nothing
    r = make(head + [cd(1.1010, 1.1030)] + up + [cd(1.1050, 1.1040)])
    assert obs(r) == []
    # (d) only bar c-1 (idx 6) is down: included -> OB is idx 6
    r = make(head + [cd(1.1010, 1.1030)] + up[:3] + [cd(1.1027, 1.1025)] + [cd(1.1018, 1.1040)])
    assert [e.attrs["ob_idx"] for e in obs(r)] == [6]
    # (e) first bar after the pivot (idx 3) is the only down candle: included (exclusive of pivot, inclusive of 3)
    r = make(head + [cd(1.1010, 1.1030)] + [cd(1.1030, 1.1020)] + up[1:] + [cd(1.1018, 1.1040)])
    assert [e.attrs["ob_idx"] for e in obs(r)] == [3]


def zig(turns, step=0.001):
    rows, p = [], turns[0]
    for t in turns[1:]:
        for _ in range(round(abs(t - p) / step)):
            q = p + step if t > p else p - step
            rows.append(cd(p, q))
            p = q
    return rows


def test_choch_break_links_bear_ob_to_last_up_candle():
    rows = zig([1.100, 1.110, 1.105, 1.118, 1.112, 1.125, 1.100])
    r = make(rows)
    brk = [e for e in obs(r) if e.attrs["break_type"] == "choch"]
    assert len(brk) == 1 and brk[0].direction == -1
    e = brk[0]
    ob_bar = rows[e.attrs["ob_idx"]]
    assert ob_bar[3] > ob_bar[0] and e.bottom == pytest.approx(ob_bar[2]) and e.top == pytest.approx(ob_bar[1])
    assert all(b[3] < b[0] for b in rows[e.attrs["ob_idx"] + 1:e.attrs["break_idx"]])  # nothing later is an up candle


# ---------------------------------------------------------------- mitigation state
def final_state(r, e):
    s = dict(e.state)
    for u in ups(r, e.event_id):
        s.update(u.changes)
    return s


def after(*extra, side=1, **kw):
    r = make(BASE + list(extra), side, **kw)
    return r, obs(r)[0], make_bars(BASE + list(extra))["ts_close"].to_list()


def test_touch_uses_bid_for_bull_and_ask_for_bear():
    # bull zone top = 1.10225. mid_l = top + 1e-4 -> mid does NOT touch, bid_l = mid_l - 2e-4 DOES
    bar = (1.1030, 1.1031, 1.10235, 1.1025)
    r, e, ts = after(bar)
    assert final_state(r, e)["touched_at"] == ts[8]
    # mid_l = top + 3e-4 -> bid_l still above top: no touch
    r, e, ts = after((1.1030, 1.1033, 1.10255, 1.1031))
    assert final_state(r, e)["touched_at"] is None
    # bear mirror: ask side
    r, e, ts = after(bar, side=-1)
    assert e.direction == -1 and final_state(r, e)["touched_at"] == ts[8]
    r, e, ts = after((1.1030, 1.1033, 1.10255, 1.1031), side=-1)
    assert final_state(r, e)["touched_at"] is None


def test_touch_reads_executable_columns_not_mid():
    rows = BASE + [(1.1030, 1.1031, 1.1020, 1.1025)]  # mid wick (1.1020) is inside the bull zone
    d = OrderBlocks("M5", "int", atr_n=2, with_registry=False, structure_params={"n_int": 2, "n_ext": 40})
    b = make_bars(rows, spread=SP).with_columns(pl.when(pl.int_range(pl.len()) == 8).then(1.1030).otherwise(pl.col("bid_l")).alias("bid_l"))
    r = run_detector(d, b)
    assert final_state(r, obs(r)[0])["touched_at"] is None
    d = OrderBlocks("M5", "int", atr_n=2, with_registry=False, structure_params={"n_int": 2, "n_ext": 40})
    b = make_bars(BASE + [(1.1030, 1.1031, 1.1028, 1.1029)], spread=SP).with_columns(
        pl.when(pl.int_range(pl.len()) == 8).then(1.1020).otherwise(pl.col("bid_l")).alias("bid_l"))
    r = run_detector(d, b)  # mid far above, bid_l says it touched: the executable column decides
    assert final_state(r, obs(r)[0])["touched_at"] is not None


def test_not_touched_on_known_at_bar_and_updates_only_after():
    r, e, ts = after()
    assert ups(r, e.event_id) == []
    r, e, ts = after((1.1030, 1.1031, 1.10235, 1.1025))
    assert all(u.known_at > e.known_at for u in ups(r, e.event_id))


def test_mitigated_by_close_vs_invalidated_by_close():
    # wick below the far edge but CLOSE inside: mitigated, not invalidated
    r, e, ts = after((1.1030, 1.1031, 1.1016, 1.1020))
    s = final_state(r, e)
    assert s["mitigated_close_at"] == ts[8] and s["touched_at"] == ts[8]
    assert s["invalidated_at"] is None and s["ended_at"] is None
    # later close below the bottom (1.10175): invalidated, ended_at == invalidated_at, tracking stops
    r, e, ts = after((1.1030, 1.1031, 1.1016, 1.1020), (1.1020, 1.1021, 1.1008, 1.1010), (1.1010, 1.1030, 1.1009, 1.1028))
    s = final_state(r, e)
    assert s["invalidated_at"] == ts[9] == s["ended_at"] and s["mitigated_close_at"] == ts[8]
    assert len(ups(r, e.event_id)) == 2  # nothing after the end
    assert r.features["ob_int_n_bull"].to_list()[8] == 1 and r.features["ob_int_n_bull"].to_list()[9] == 0
    # bear mirror: close above the top invalidates
    r, e, ts = after((1.1030, 1.1031, 1.1016, 1.1020), (1.1020, 1.1021, 1.1008, 1.1010), side=-1)
    assert final_state(r, e)["invalidated_at"] == ts[9]


def test_close_on_edge_is_inside_and_expiry_and_cap():
    r, e, ts = after((1.1030, 1.1031, 1.1020, TOP))
    assert final_state(r, e)["mitigated_close_at"] == ts[8]
    r, e, ts = after(*[(1.1030, 1.1032, 1.1029, 1.1031)] * 4, max_age=3)
    s = final_state(r, e)
    assert s["expired_at"] == s["ended_at"] == ts[10] and s["invalidated_at"] is None  # born idx 7, age 3 at idx 10


def test_state_folding_and_event_never_changes():
    r, e, ts = after((1.1030, 1.1031, 1.1016, 1.1020), (1.1020, 1.1021, 1.1008, 1.1010))
    allu = [u for s in r.steps for u in s.state_updates]
    assert fold_state(e, allu, ts[7])["touched_at"] is None and fold_state(e, allu, ts[8])["touched_at"] == ts[8]
    assert dict(e.state)["ended_at"] is None  # the emitted event object is untouched


def test_exact_far_edge_close_is_not_invalidation_bull_and_bear():
    # close == bottom (bull) / == top (bear): inside the zone -> mitigated, NOT invalidated (strict beyond-edge rule)
    r, e, ts = after((1.1030, 1.1031, 1.1016, BOT))
    s = final_state(r, e)
    assert s["mitigated_close_at"] == ts[8] and s["invalidated_at"] is None and s["ended_at"] is None
    r, e, ts = after((1.1030, 1.1031, 1.1016, math.nextafter(BOT, -math.inf)))
    assert final_state(r, e)["invalidated_at"] == ts[8]
    # bear: the mirror of a bull row with close BOT lands exactly on the bear zone's top (MID - BOT)
    r, e, ts = after((1.1030, 1.1031, 1.1016, BOT), side=-1)
    assert e.top == MID - BOT
    s = final_state(r, e)
    assert s["mitigated_close_at"] == ts[8] and s["invalidated_at"] is None
    r, e, ts = after((1.1030, 1.1031, 1.1016, math.nextafter(BOT, -math.inf)), side=-1)
    assert final_state(r, e)["invalidated_at"] == ts[8]


def test_born_state_break_bar_itself_touches():
    # no-gap break bar opens inside the zone: its wick touches on the BREAK bar (ts[7] == known_at). Causal: <= known_at.
    r = make(BASE_NOGAP)
    (e,) = obs(r)
    ts = make_bars(BASE_NOGAP)["ts_close"].to_list()
    assert dict(e.state) == {"touched_at": ts[7], "mitigated_close_at": None, "invalidated_at": None, "ended_at": None}
    assert e.state["touched_at"] == e.known_at and ups(r, e.event_id) == []
    # touched at birth => no duplicate touched_at update later; the features see it as touched and active
    assert r.features["ob_int_n_bull"].to_list()[7] == 1 and r.features["ob_int_bull_touched"].to_list()[7] == 1
    (m,) = obs(make(BASE_NOGAP, -1))
    assert m.state["touched_at"] == ts[7]
    r, e, ts = after((1.1030, 1.1031, 1.10235, 1.1025))  # gapped break, touched on the later bar only
    assert e.state["touched_at"] is None and final_state(r, e)["touched_at"] == ts[8]


def test_born_state_mitigated_and_never_reemitted():
    # break bar closes INSIDE ... impossible (must close above the swing), so mitigate on the bar between: bars 7,8
    rows = _PRE + [cd(1.1017, 1.1020), cd(1.1020, 1.1045)]  # bar 7 up-close inside zone, bar 8 breaks
    r = make(rows)
    (e,) = obs(r)
    ts = make_bars(rows)["ts_close"].to_list()
    assert e.attrs["ob_idx"] == 6 and e.attrs["break_idx"] == 8
    assert e.state["touched_at"] == ts[7] == e.state["mitigated_close_at"] and e.state["invalidated_at"] is None
    assert ups(r, e.event_id) == []  # nothing to add: touch and mitigation already in the initial state


def test_born_invalidated_ob_is_emitted_but_not_tracked():
    # r1 "OB2": bar 7 is an up-close gapped BELOW the zone (close 1.1005 < bottom), bar 8 breaks the swing high
    rows = _PRE + [cd(1.1000, 1.1005), cd(1.1005, 1.1040)]
    r = make(rows)
    (e,) = obs(r)
    ts = make_bars(rows)["ts_close"].to_list()
    assert e.attrs["ob_idx"] == 6 and e.attrs["break_idx"] == 8 and e.known_at == ts[8]
    assert dict(e.state) == {"touched_at": ts[7], "mitigated_close_at": None, "invalidated_at": ts[7], "ended_at": ts[7]}
    assert all(t <= e.known_at for t in e.state.values() if t is not None)  # causal: no timestamp after known_at
    f = r.features
    assert f["ob_int_new"].to_list()[8] == 1  # the event exists ...
    assert f["ob_int_n_bull"].to_list()[8] == 0 and f["ob_int_inside"].to_list()[8] == 0  # ... but is not active
    assert math.isnan(f["ob_int_bull_age"].to_list()[8])
    assert ups(r, e.event_id) == []  # never tracked
    assert fold_state(e, [u for st in r.steps for u in st.state_updates], ts[-1])["invalidated_at"] == ts[7]
    # bear mirror
    (m,) = obs(make(rows, -1))
    assert m.state["invalidated_at"] == ts[7] == m.state["ended_at"]
    # replay stops at the first invalidation: a later bar that would touch/mitigate does not overwrite it
    rows2 = _PRE + [cd(1.1000, 1.1005), cd(1.1005, 1.1019), cd(1.1019, 1.1045)]
    (e2,) = obs(make(rows2))
    assert e2.state["invalidated_at"] == ts[7] and e2.state["mitigated_close_at"] is None


# ---------------------------------------------------------------- attributes
def test_disp_score_and_fvg_left():
    b = make_bars(BASE, spread=SP)
    disp = Displacement("M5", atr_n=2)
    scores = [disp.update(x).features["disp_score"] for x in b.iter_rows(named=True)]
    (e,) = obs(make(BASE))
    assert e.attrs["disp_score"] == pytest.approx(scores[7]) and e.attrs["fvg_left"] is False
    gap = BASE[:5] + [cd(1.1015, 1.1018), cd(1.1020, 1.1017), cd(1.1030, 1.1045)]  # low[7] 1.10295 > high[5] 1.10185
    (g,) = obs(make(gap))
    assert g.attrs["fvg_left"] is True and g.attrs["ob_idx"] == 6
    (bear,) = obs(make(gap, -1))
    assert bear.attrs["fvg_left"] is True  # mirrored bear gap in the bear direction
    assert g.attrs["disp_score"] is not None


def test_disp_score_window_excludes_the_ob_candle():
    # OB candle (idx 6) has a huge body; the break bar (idx 7) a small one. disp_score is the max over (ob, c] only.
    rows = _PRE[:6] + [cd(1.1022, 1.0995), cd(1.1000, 1.1032)]
    b = make_bars(rows, spread=SP)
    disp = Displacement("M5", atr_n=2)
    scores = [disp.update(x).features["disp_score"] for x in b.iter_rows(named=True)]
    (e,) = obs(make(rows))
    assert e.attrs["ob_idx"] == 6 and scores[6] > scores[7]
    assert e.attrs["disp_score"] == pytest.approx(scores[7])


def gaps(rows, spread):
    """{bar idx: direction} of the FVGs the composed detector sees (same params as make())."""
    r = run_detector(FVG("M5", atr_n=2, spread_min_periods=1, k=0.1, q=1), make_bars(rows, spread=spread))
    return {i: st.events[0].direction for i, st in enumerate(r.steps) if st.events}


def test_fvg_left_excludes_gap_known_at_ob_bar_and_requires_same_direction():
    # bull gap whose candle 3 IS the OB candle (idx 6; low 1.10235 > high[4] 1.10205): known_at == OB close, not in (ob, c]
    rows = _PRE[:5] + [cd(1.1020, 1.1026), cd(1.1028, 1.1024), cd(1.1024, 1.1040)]
    r = make(rows, spread=1e-4)
    (e,) = obs(r)
    assert e.attrs["ob_idx"] == 6 and e.attrs["fvg_left"] is False
    assert gaps(rows, 1e-4).get(6) == 1  # a bull gap really formed at the OB bar (guards the fixture)
    # opposite-direction gap inside (ob, c]: bear gap at idx 7 (high 1.10055 < low[5]) does not count for a bull OB
    rows = _PRE + [cd(1.1000, 1.1005), cd(1.1005, 1.1040)]
    r = make(rows)
    assert gaps(rows, SP).get(7) == -1  # fixture: a bear gap formed at idx 7
    (e,) = obs(r)
    assert e.attrs["fvg_left"] is False
    # and the same-direction gap inside the window still counts (see test_disp_score_and_fvg_left)


LIQ = [cd(1.1020, 1.1015), cd(1.1015, 1.1008), cd(1.1008, 1.1000), cd(1.1002, 1.1010), cd(1.1010, 1.1020),
       cd(1.1020, 1.1035), cd(1.1035, 1.1045), cd(1.1045, 1.1030), cd(1.1030, 1.1020)]


def test_liquidity_taken_swing_low_swept_by_ob_candle_extreme():
    taken = LIQ + [(1.1020, 1.1021, 1.0998, 1.1003), cd(1.1005, 1.1060)]  # OB wick below swing low 1.09995
    (e,) = obs(make(taken, spread=1e-4))
    assert e.attrs["ob_idx"] == 9 and e.attrs["liquidity_taken"] is True and "swing_low" in e.attrs["liquidity_types"]
    (n,) = obs(make(LIQ + [(1.1020, 1.1021, 1.1001, 1.1003), cd(1.1005, 1.1060)], spread=1e-4))
    assert n.attrs["liquidity_taken"] is False and n.attrs["liquidity_types"] == ()
    (m,) = obs(make(taken, -1, spread=1e-4))  # mirror: swing high swept by a bear OB's high
    assert m.direction == -1 and "swing_high" in m.attrs["liquidity_types"]
    # a swing low already traded through BEFORE the OB candle is no longer liquidity
    stale = LIQ[:5] + [(1.1020, 1.1021, 1.0990, 1.1022)] + LIQ[5:] + [(1.1020, 1.1021, 1.0998, 1.1003), cd(1.1005, 1.1060)]
    es = obs(make(stale, spread=1e-4))
    assert all("swing_low" not in e.attrs["liquidity_types"] for e in es if e.attrs["ob_idx"] == 10)


def test_liquidity_swing_confirmed_exactly_at_ob_close_does_not_count():
    # swing low pivot idx 9 (n_int=2 -> known at idx 11 = the OB candle's close). The OB candle's bid_l is below the
    # swing price, but the swing was not yet known when the candle closed -> not liquidity. Control: OB one bar later.
    pre = LIQ[:9] + [cd(1.1020, 1.1005), cd(1.1008, 1.1015)]  # idx 9 pivot low (mid_l 1.10045), idx 10 up
    at_close = pre + [cd(1.1012, 1.1006), cd(1.1006, 1.1050)]  # idx 11 OB candle (bid_l 1.10035 < 1.10045), 12 breaks
    (e,) = [x for x in obs(make(at_close, spread=4e-4)) if x.attrs["ob_idx"] == 11]
    assert e.attrs["liquidity_taken"] is False and e.attrs["liquidity_types"] == ()
    later = pre + [cd(1.1008, 1.1012), cd(1.1012, 1.1006), cd(1.1006, 1.1050)]  # OB candle idx 12, swing known at 11
    (e,) = [x for x in obs(make(later, spread=4e-4)) if x.attrs["ob_idx"] == 12]
    assert e.attrs["liquidity_taken"] is True and e.attrs["liquidity_types"] == ("swing_low",)


def test_liquidity_from_registry_round_level():
    taken = LIQ + [(1.1020, 1.1021, 1.0998, 1.1003), cd(1.1005, 1.1060)]
    (e,) = obs(make(taken, spread=1e-4, with_registry=True))
    assert e.attrs["liquidity_taken"] is True and any("round" in t for t in e.attrs["liquidity_types"])


# ---------------------------------------------------------------- features, causality, contract
def test_features_nearest_active_and_inside():
    r, e, ts = after((1.1030, 1.1031, 1.1016, 1.1020), (1.1020, 1.1030, 1.1019, 1.1028))
    f = r.features
    assert f["ob_int_bull_dist_pips"].to_list()[7] == pytest.approx((1.1040 - TOP) / 1e-4)
    assert f["ob_int_inside"].to_list()[8] == 1 and f["ob_int_bull_dist_atr"].to_list()[8] == 0
    assert f["ob_int_bull_age"].to_list()[9] == 2 and f["ob_int_bull_touched"].to_list()[9] == 1
    assert f["ob_int_bull_dist_pips"].to_list()[9] == pytest.approx((1.1028 - TOP) / 1e-4)
    assert math.isnan(f["ob_int_bear_dist_pips"].to_list()[9]) and f["ob_int_n_bear"].to_list()[9] == 0
    assert f["ob_int_n_near"].to_list()[9] >= 0 and f["ob_int_bull_fvg_left"].to_list()[9] == 0


def test_validation():
    with pytest.raises(ValueError):
        OrderBlocks("M5", "x")
    with pytest.raises(ValueError):
        OrderBlocks("M5", max_age=0)


@pytest.mark.parametrize("scale,n", [("int", 400), ("ext", 3000), ("both", 1500)])
def test_detector_contract(scale, n):
    assert_detector_contract(lambda: OrderBlocks("M5", scale), random_bars(n, seed=3), n_trials=8)
