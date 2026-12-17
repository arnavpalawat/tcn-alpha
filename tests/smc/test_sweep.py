import math

from tcn_alpha.smc.core import run_detector
from tcn_alpha.smc.equal_levels import EqualLevels
from tcn_alpha.smc.registry import LevelRegistry
from tcn_alpha.smc.swings import SwingPivots
from tcn_alpha.smc.sweep import SweepDetector
from tcn_alpha.smc.testing import assert_detector_contract, make_bars, random_bars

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
