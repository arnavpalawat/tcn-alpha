import math

from tcn_alpha.smc.core import run_detector
from tcn_alpha.smc.equal_levels import EqualLevels
from tcn_alpha.smc.registry import LevelRegistry
from tcn_alpha.smc.swings import SwingPivots
from tcn_alpha.smc.indicators import ATR
from tcn_alpha.smc.sweep import DEFAULT_GROUPS, SweepDetector
from tcn_alpha.smc.testing import assert_detector_contract, check_t1, make_bars, random_bars

BASE = (1.1000, 1.1004, 1.0996, 1.1000)
L_HI, L_LO = 1.1010, 1.0990  # swing high / low level: spike bar at idx 23, confirmed (n=3) at idx 26
T = 27  # first bar after the level is knowable


def swing_events(bars):
    return [e for s in run_detector(SwingPivots("M5"), bars).steps for e in s.events]


def bsl_bars(tail):
    """20 flat bars (ATR seed), 3 flat, a spike high at 23, 3 flat; then `tail` (mid OHLC) from idx 27."""
    rows = [BASE] * 23 + [(1.1000, L_HI, 1.0996, 1.1000)] + [BASE] * 3 + list(tail)
    return make_bars(rows)


def ssl_bars(tail):
    rows = [BASE] * 23 + [(1.1000, 1.1004, L_LO, 1.1000)] + [BASE] * 3 + list(tail)
    return make_bars(rows)


def det(bars, N=3):
    return SweepDetector("M5", N=N, registry=LevelRegistry("M5", swings=swing_events(bars)), groups={"swing"})


def run(bars, N=3):
    res = run_detector(det(bars, N), bars)
    evs = [(i, e) for i, s in enumerate(res.steps) for e in s.events]
    ups = [(i, u) for i, s in enumerate(res.steps) for u in s.state_updates]
    return res, evs, ups


def beyond(c):
    return (1.1005, 1.1020, 1.1003, c)


def test_wick_sweep_resolves_at_breach_bar_on_ask():
    bars = bsl_bars([(1.1000, 1.1020, 1.0998, 1.1005)] + [BASE] * 5)
    _, evs, ups = run(bars)
    (i, e), (iu, u) = evs[0], ups[0]
    assert i == T == iu and len(evs) == 1 and len(ups) == 1
    assert e.type == "sweep_breach" and e.direction == 1 and e.known_at == bars["ts_close"][T] == e.anchor_at
    assert math.isclose(e.price, L_HI) and e.attrs["level_type"] == "swing_high" and e.attrs["side"] == "BSL"
    assert math.isclose(e.attrs["penetration_pips"], (1.1020 + 0.00005 - L_HI) / 0.0001) and e.attrs["penetration_atr"] > 0
    assert e.state["resolved_class"] is None  # the Event itself carries no outcome
    assert u.event_id == e.event_id and u.changes["resolved_class"] == "wick_sweep" and u.changes["bars_beyond"] == 0
    assert u.changes["resolved_at"] == u.known_at == bars["ts_close"][T]


def test_failed_breakout_known_at_t_plus_j():
    tail = [beyond(1.1015), beyond(1.1012), (1.1012, 1.1013, 1.1006, 1.1008), BASE, BASE]
    bars = bsl_bars(tail)
    _, evs, ups = run(bars)
    assert [i for i, _ in evs] == [T] and [i for i, _ in ups] == [T + 2]
    u = ups[0][1]
    assert u.changes["resolved_class"] == "failed_breakout" and u.changes["bars_beyond"] == 2
    assert u.known_at == bars["ts_close"][T + 2] and u.changes["ended_at"] == u.known_at


def test_failed_breakout_at_exactly_N_and_held_after_N():
    inside = (1.1012, 1.1013, 1.1006, 1.1008)
    b = bsl_bars([beyond(1.1015), beyond(1.1015), beyond(1.1015), inside, BASE, BASE])
    ups = run(b)[2]
    assert [(i, u.changes["resolved_class"]) for i, u in ups] == [(T + 3, "failed_breakout")]
    b = bsl_bars([beyond(1.1015)] * 3 + [beyond(1.1015), inside, BASE])
    _, evs, ups = run(b)
    (iu, u), = ups
    assert iu == T + 3 and u.changes["resolved_class"] == "held_breakout" and u.changes["bars_beyond"] == 4
    assert u.known_at == b["ts_close"][T + 3]  # the later back-inside close at T+4 is irrelevant
    assert len(evs) == 1  # the level is swept once and never re-breached
    assert [u.changes["resolved_class"] for _, u in run(b, N=5)[2]] == ["failed_breakout"]


def test_ssl_breach_on_bid_and_sign_conventions():
    # L_LO = 1.0990, eps >= 1.2 pip. mid low 1.09895 (below L on mid) -> bid_l 1.0989 > L - eps = 1.09888: no breach.
    near = (1.0995, 1.0997, 1.09895, 1.0996)
    bars = ssl_bars([near, BASE, (1.0995, 1.0997, 1.0986, 1.0985)] + [(1.0985, 1.0987, 1.0982, 1.0984)] * 4)
    _, evs, ups = run(bars)
    (i, e), = evs
    assert i == T + 2 and e.direction == -1 and e.attrs["side"] == "SSL" and e.attrs["level_type"] == "swing_low"
    assert e.attrs["close_beyond"] is True
    assert [(i, u.changes["resolved_class"]) for i, u in ups] == [(T + 5, "held_breakout")]
    # close back above L_LO within N: failed
    bars = ssl_bars([BASE, BASE, (1.0995, 1.0997, 1.0986, 1.0985), (1.0990, 1.0996, 1.0987, 1.0993), BASE, BASE])
    assert [(i, u.changes["resolved_class"]) for i, u in run(bars)[2]] == [(T + 3, "failed_breakout")]


def test_breach_uses_ask_not_mid_for_bsl():
    # mid high 1.10108 is below L + eps (1.10112) on mid, but the ASK high (1.10113) is above: breach
    assert len(run(bsl_bars([(1.1000, 1.10108, 1.0998, 1.1005)] + [BASE] * 4))[1]) == 1
    assert len(run(bsl_bars([(1.1000, 1.10105, 1.0998, 1.1005)] + [BASE] * 4))[1]) == 0


def test_resolved_class_never_in_features_and_not_future_dependent():
    pre = [beyond(1.1015), beyond(1.1012)]
    fail = bsl_bars(pre + [(1.1012, 1.1013, 1.1006, 1.1008), BASE])
    held = bsl_bars(pre + [beyond(1.1012), beyond(1.1012), BASE])
    rf, rh = run(fail)[0], run(held)[0]
    for r in (rf, rh):
        assert not any("class" in c or "resolved" in c for c in r.features.columns)
        assert all(c.startswith("swp_") for c in r.features.columns if c != "ts_close")
    cols = [c for c in rf.features.columns if c != "ts_close"]
    for i in range(T, T + 2):  # bars before the outcomes diverge: features identical bit-for-bit
        a, b = rf.features.row(i, named=True), rh.features.row(i, named=True)
        assert all((a[c] == b[c]) or (math.isnan(a[c]) and math.isnan(b[c])) for c in cols)
    f = rf.features
    assert f["swp_n_breach_bsl_k"][T] == 1 and f["swp_bars_since_breach_bsl"][T + 1] == 1
    assert f["swp_n_beyond_bsl"][T] == 1 and f["swp_n_beyond_bsl"][T + 2] == 0  # back inside on the CURRENT close
    assert f["swp_last_close_beyond_bsl"][T] == 1.0 and math.isnan(f["swp_last_close_beyond_ssl"][T])


def test_contract_swing_levels_and_defaults():
    bars = random_bars(500, seed=4, sigma=0.0006)
    assert_detector_contract(lambda b: SweepDetector("M5", registry=LevelRegistry("M5", swings=swing_events(b)),
                                                     groups={"swing"}), bars, n_trials=8)
    assert_detector_contract(lambda: SweepDetector("M5", equal_levels=EqualLevels("M5", c=0.6, s=4)), bars, n_trials=8)
    assert_detector_contract(lambda: SweepDetector("M5"), bars, n_trials=6)


def test_default_sweep_registry_owns_swings_and_breaches_swing_levels():
    bars = random_bars(900, seed=4, sigma=0.0006)
    res = run_detector(SweepDetector("M5"), bars)
    sw = [e for s in res.steps for e in s.events if e.attrs["group"] == "swing"]
    assert sw and all(e.attrs["level_type"] in ("swing_high", "swing_low") for e in sw)


# ---------------------------------------------------------------- Gate 1: dedupe, placebo, propagation, gaps
HIT = (1.1000, 1.1020, 1.0998, 1.1005)  # wick through 1.1010 (ask high above L + eps), closes back inside


def level_events(res):
    """(bar idx, event) of sweep events at L_HI (drops the unrelated 1.1000 round-number breach at bar 1)."""
    return [(i, e) for i, s in enumerate(res.steps) for e in s.events if math.isclose(e.price, L_HI)]


def ext_int_bars():
    """Spike high 1.1010 at idx 30 with 15 flat bars each side: the SAME pivot is an int AND an ext level."""
    return make_bars([BASE] * 30 + [(1.1000, L_HI, 1.0996, 1.1000)] + [BASE] * 15 + [HIT] + [BASE] * 5)


def test_int_and_ext_same_pivot_is_one_sweep_event():
    bars = ext_int_bars()
    res = run_detector(SweepDetector("M5"), bars)
    (i, e), = level_events(res)
    ups = [u for s in res.steps for u in s.state_updates if u.event_id == e.event_id]
    assert i == 46 and e.attrs["n_levels"] == 2
    assert e.attrs["scales"] == ("ext", "int") and e.attrs["level_types"] == ("swing_high",) * 2
    assert e.attrs["groups"] == ("swing", "swing") and len(set(e.attrs["level_ids"])) == 2
    assert e.attrs["primary_scale"] == "ext" and e.attrs["primary_level_id"] == e.attrs["level_ids"][0]
    assert e.event_id == f"swp:M5:{e.attrs['primary_level_id']}" and ":ext:" in e.event_id
    assert len(ups) == 1  # resolution applies to the merged event, once
    f = res.features
    assert f["swp_n_breach_bsl_k"][46] == 1 and f["swp_n_beyond_bsl"][46] == 0


def test_merged_event_stable_under_truncation():
    check_t1(lambda: SweepDetector("M5"), ext_int_bars(), n_trials=10)


def test_swing_and_eq_same_price_same_bar_is_one_event_eq_primary():
    rows = [BASE] * 23 + [(1.1000, L_HI, 1.0996, 1.1000)] + [BASE] * 5 + [(1.1000, L_HI, 1.0996, 1.1000)] + [BASE] * 3 + [HIT, BASE, BASE]
    bars = make_bars(rows)  # EQH of two int pivots at 1.1010 (span 6 >= s=5), emitted at 32; every pivot is also a swing level
    res = run_detector(SweepDetector("M5"), bars)
    (i, e), = level_events(res)
    assert i == 33 and e.attrs["n_levels"] == 3 and e.attrs["primary_group"] == "eq"
    assert e.attrs["groups"] == ("eq", "swing", "swing") and e.attrs["primary_level_type"] == "eqh"
    assert e.event_id.startswith("swp:M5:eq:M5:int:eqh:")
    assert res.features["swp_n_breach_bsl_k"][33] == 1


def test_levels_at_distinct_ticks_are_not_merged():
    # two swing highs 1 pipette (0.1 pip, > 0.05 pip tol) apart, both breached on one bar: two events
    rows = [BASE] * 23 + [(1.1000, 1.10100, 1.0996, 1.1000)] + [BASE] * 5 + [(1.1000, 1.10101, 1.0996, 1.1000)] + [BASE] * 3 + [HIT, BASE]
    evs = [e for s in run_detector(SweepDetector("M5", groups={"swing"}), make_bars(rows)).steps for e in s.events]
    assert sorted(e.price for e in evs) == [1.1010, 1.10101] and all(e.attrs["n_levels"] == 1 for e in evs)


def test_unemitted_eq_group_is_swept_silently():
    # two int pivots 4 bars apart (< s=5) at 1.1010 form a group that is never emitted; it must never produce a
    # sweep. With EqualLevels as the only source the breach bar yields no event/update at all (intended: only
    # EMITTED liq_level events are levels; the registry's swing levels are a different source).
    rows = [BASE] * 23 + [(1.1000, L_HI, 1.0996, 1.1000)] + [BASE] * 3 + [(1.1000, L_HI, 1.0996, 1.1000)] + [BASE] * 3 + [HIT] + [BASE] * 4
    res = run_detector(SweepDetector("M5", equal_levels=EqualLevels("M5", s=5)), make_bars(rows))
    assert not [e for s in res.steps for e in s.events] and not [u for s in res.steps for u in s.state_updates]
    assert res.features["swp_n_breach_bsl_k"].sum() == 0


def test_swing_level_not_breachable_before_release():
    # bars between pivot (23) and confirmation (26) stay just under L; nothing may breach at or before the release bar
    rows = [BASE] * 23 + [(1.1000, L_HI, 1.0996, 1.1000)] + [(1.1000, 1.10095, 1.0996, 1.1000)] * 3 + [HIT] + [BASE] * 3
    bars = make_bars(rows)
    res = run_detector(SweepDetector("M5", groups={"swing"}), bars)
    first = [i for i, s in enumerate(res.steps) if s.events or s.state_updates]
    assert first and first[0] == 27  # release at 26 (n=3); the first bar that can breach is 27
    reg = LevelRegistry("M5", swings="own")
    rel, brc = [], []
    for i, b in enumerate(bars.iter_rows(named=True)):
        st = reg.update(b)
        rel += [i for e in st.events if e.attrs["group"] == "swing"]
        brc += [i for u in st.state_updates if "swing" in u.event_id]
    assert rel and min(rel) == 26 and min(brc) == 27


def test_default_groups_exclude_placebo_and_ablation_opt_in():
    assert "placebo" not in DEFAULT_GROUPS and {"eq", "swing", "round", "pd"} <= DEFAULT_GROUPS
    bars = random_bars(1500, seed=4, sigma=0.0008)
    live = {g for s in run_detector(SweepDetector("M5"), bars).steps for e in s.events for g in e.attrs["groups"]}
    assert live and "placebo" not in live
    abl = {g for s in run_detector(SweepDetector("M5", groups=DEFAULT_GROUPS | {"placebo"}), bars).steps
           for e in s.events for g in e.attrs["groups"]}
    assert "placebo" in abl
    assert all(e.attrs["group"] == "placebo" for s in run_detector(SweepDetector("M5", groups={"placebo"}), bars).steps
               for e in s.events)


def test_parameters_propagate_to_default_sources_and_penetration_atr_uses_atr_n():
    d = SweepDetector("M5", atr_n=5, spread_col="spread_mean", n_int=2, n_ext=7, pip=0.0001)
    reg, eq = d._sources
    assert reg._atr.n == eq._atr.n == d._atr.n == 5
    assert reg.spread_col == eq.spread_col == "spread_mean" and reg.pip == eq.pip == 0.0001
    assert [sc.n for sc in reg._swing_src.scales] == [2, 7] == [sc.n for sc in eq._sw.scales]
    # penetration_atr must be pen / Wilder ATR(5)[t-1] (the spike bar makes ATR(5) differ from ATR(14))
    bars = ext_int_bars()
    res = run_detector(SweepDetector("M5", atr_n=5, n_ext=15), bars)
    e = level_events(res)[0][1]
    a5, a14 = ATR(5), ATR(14)
    for r in bars.head(46).iter_rows(named=True):
        a5.update(r["mid_h"], r["mid_l"], r["mid_c"])
        a14.update(r["mid_h"], r["mid_l"], r["mid_c"])
    pen = e.attrs["penetration_pips"] * 0.0001
    assert math.isclose(e.attrs["penetration_atr"], pen / a5.value) and not math.isclose(a5.value, a14.value)
