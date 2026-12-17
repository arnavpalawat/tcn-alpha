import math

from tcn_alpha.smc.core import run_detector
from tcn_alpha.smc.equal_levels import EqualLevels
from tcn_alpha.smc.indicators import ATR
from tcn_alpha.smc.testing import assert_detector_contract, make_bars, random_bars

BASE = (1.1000, 1.1004, 1.0996, 1.1000)


def series(n, highs=None, lows=None):
    """Flat base bars; `highs`/`lows` map bar index -> mid high / low of a spike (a swing pivot, n=3)."""
    rows = []
    for i in range(n):
        o, h, l, c = BASE
        rows.append((o, (highs or {}).get(i, h), (lows or {}).get(i, l), c))
    return make_bars(rows)


def run(bars, **kw):
    res = run_detector(EqualLevels("M5", **kw), bars)
    evs = [(i, e) for i, s in enumerate(res.steps) for e in s.events]
    ups = [(i, u) for i, s in enumerate(res.steps) for u in s.state_updates]
    return res, evs, ups


def atr_before(bars, idx):
    a = ATR(14)
    for r in bars.head(idx).iter_rows(named=True):
        a.update(r["mid_h"], r["mid_l"], r["mid_c"])
    return a.value


def test_contract():
    bars = random_bars(500, seed=2)
    assert_detector_contract(lambda: EqualLevels("M5", c=0.5, s=4), bars, n_trials=8)
    assert_detector_contract(lambda: EqualLevels("M5", c=0.5, s=4, scale="ext", n_ext=6), bars, n_trials=8)


def test_eqh_emitted_at_second_member_known_at():
    bars = series(60, highs={20: 1.1010, 30: 1.10105})
    _, evs, ups = run(bars)
    assert len(evs) == 1 and not ups
    i, e = evs[0]
    assert i == 33 and e.known_at == bars["ts_close"][33]  # second pivot (anchor 30) is knowable at 30 + n
    assert e.anchor_at == bars["ts_close"][30] and e.known_at >= e.anchor_at
    assert e.type == "liq_level" and e.attrs["level_type"] == "eqh" and e.attrs["side"] == "BSL" and e.attrs["group"] == "eq"
    assert math.isclose(e.price, 1.10105) and e.attrs["n_members_at_emit"] == 2 and e.state["swept_at"] is None


def test_eql_mirror_outermost_is_lowest():
    bars = series(60, lows={20: 1.0990, 30: 1.09895})
    _, evs, _ = run(bars)
    (i, e), = evs
    assert i == 33 and e.attrs["level_type"] == "eql" and e.attrs["side"] == "SSL" and math.isclose(e.price, 1.09895)


def test_tolerance_edge_joins_and_just_outside_does_not():
    h1, h2 = 1.1010, 1.10104
    bars = series(60, highs={20: h1, 30: h2})
    c_edge = (h2 - h1) / atr_before(bars, 33)  # |p - level| == c * ATR[t-1] exactly
    assert len(run(bars, c=c_edge * (1 + 1e-9))[1]) == 1
    assert run(bars, c=c_edge * (1 - 1e-9))[1] == []


def test_no_atr_no_join():
    bars = series(14, highs={3: 1.1010, 9: 1.1010})  # second pivot confirmed at idx 12 < ATR seed (14 bars)
    assert run(bars)[1] == []


def test_spacing_rule_and_third_member_emits():
    # anchors 10 and 14 are only 4 apart (< s=5): joined silently, nothing emitted; anchor 20 makes the span 10
    bars = series(60, highs={20: 1.1010, 24: 1.10102, 30: 1.10104})
    _, evs, _ = run(bars)
    (i, e), = evs
    assert i == 33 and e.attrs["n_members_at_emit"] == 3 and math.isclose(e.price, 1.10104)
    assert run(series(60, highs={20: 1.1010, 24: 1.10102}))[1] == []
    assert len(run(series(60, highs={20: 1.1010, 24: 1.10102}), s=4)[1]) == 1  # s=4 is satisfied by 4 bars apart


def test_growth_is_a_state_update_and_event_never_changes():
    bars = series(70, highs={20: 1.1010, 30: 1.10104, 40: 1.10108})
    res, evs, ups = run(bars)
    (_, e), (iu, u) = evs[0], ups[0]
    assert len(evs) == 1 and len(ups) == 1 and iu == 43 and u.event_id == e.event_id
    assert math.isclose(e.price, 1.10104) and math.isclose(u.changes["level"], 1.10108) and u.changes["n_members"] == 3
    assert math.isclose(e.state["level"], 1.10104)  # emitted fields never edited


def test_swept_group_is_not_regrouped_and_breach_is_on_ask():
    # level 1.10104. mid high 1.1011 -> ask_h 1.10115 < L + eps (eps >= spread + 0.2 pip = 1.2 pip): NOT a breach.
    # mid high 1.1013 -> ask_h 1.10135 > 1.10116: breach. A later pivot at the same price must not join the swept group.
    b = {20: 1.1010, 30: 1.10104, 40: 1.1011, 50: 1.1013, 60: 1.10104, 70: 1.10104}
    bars = series(90, highs=b)
    _, evs, ups = run(bars)
    swept = [(i, u) for i, u in ups if u.changes.get("swept_kind") == "breach"]
    assert [i for i, _ in swept] == [50]  # ask side, strictly after emission (bar 33)
    assert swept[0][1].changes["swept_at"] == bars["ts_close"][50]
    # pivot 40 (1.1011) joined before the breach (growth), the post-breach pivots 60/70 form a NEW group
    assert [i for i, _ in evs] == [33, 73]
    assert evs[0][1].event_id != evs[1][1].event_id
    assert not any(i > 50 and "n_members" in u.changes for i, u in ups)


def test_eql_breach_on_bid():
    # level 1.0989. mid low 1.0989 with spread 1 pip: bid_l 1.09885 > L - eps (1.09878): no breach; mid low 1.0986: breach.
    bars = series(70, lows={20: 1.0990, 30: 1.0989, 40: 1.09885, 50: 1.0986})
    _, _, ups = run(bars)
    assert [i for i, u in ups if u.changes.get("swept_kind") == "breach"] == [50]


def test_features_nan_then_populated():
    bars = series(60, highs={20: 1.1010, 30: 1.10104})
    res, _, _ = run(bars)
    f = res.features
    assert math.isnan(f["eq_bsl_dist_pips"][32]) and f["eq_bsl_n_members"][33] == 2
    assert math.isclose(f["eq_bsl_dist_pips"][33], (1.10104 - 1.1000) / 0.0001) and f["eq_bsl_age"][36] == 3
    assert math.isnan(f["eq_ssl_dist_pips"][40])
