import math

import pytest

from smc_ml.smc.core import run_detector
from smc_ml.smc.swings import SwingPivots
from smc_ml.smc.testing import T0, assert_detector_contract, make_bars, random_bars


def bars_from(highs, lows):
    return make_bars([((h + l) / 2, h, l, (h + l) / 2) for h, l in zip(highs, lows)])


def evs(det, bars):
    r = run_detector(det, bars)
    return [e for s in r.steps for e in s.events], r


def mini(n_int=2, n_ext=4):
    return SwingPivots("M5", n_int=n_int, n_ext=n_ext)


# highs peak at idx 4 (1.10), lows trough at idx 8 (1.00): flat elsewhere sloping
H = [1.01, 1.02, 1.03, 1.04, 1.10, 1.04, 1.03, 1.02, 1.01, 1.02, 1.03, 1.04, 1.05]
L = [h - 0.005 for h in H]
L[8] = 0.99


def test_hand_checked_pivots_and_lag():
    bars = bars_from(H, L)
    es, _ = evs(mini(), bars)
    by = {(e.attrs["scale"], e.type): e for e in es}
    hi, lo = by[("int", "swing_high")], by[("int", "swing_low")]
    assert hi.price == 1.10 and hi.anchor_at == bars["ts_close"][4] and hi.known_at == bars["ts_close"][6]
    assert lo.price == 0.99 and lo.anchor_at == bars["ts_close"][8] and lo.known_at == bars["ts_close"][10]
    assert hi.attrs["n"] == 2 and hi.attrs["bars_lag"] == 2 and hi.direction == 1 and lo.direction == -1
    ext = by[("ext", "swing_high")]
    assert ext.anchor_at == bars["ts_close"][4] and ext.known_at == bars["ts_close"][8] and ext.attrs["n"] == 4
    assert by[("ext", "swing_low")].anchor_at == bars["ts_close"][8] and by[("ext", "swing_low")].known_at == bars["ts_close"][12]


def test_known_at_is_anchor_plus_n_bars_and_never_at_anchor():
    bars = random_bars(400, seed=3)
    closes = bars["ts_close"].to_list()
    es, _ = evs(SwingPivots("M5"), bars)
    assert es
    for e in es:
        assert closes.index(e.known_at) - closes.index(e.anchor_at) == e.attrs["n"] > 0
        assert e.known_at != e.anchor_at


def test_scales_params_and_unique_ids():
    es, _ = evs(SwingPivots("M5", n_int=2, n_ext=7), random_bars(400, seed=1))
    assert {e.attrs["n"] for e in es} == {2, 7}
    ids = [e.event_id for e in es]
    assert len(ids) == len(set(ids))
    assert any(e.attrs["scale"] == "int" for e in es) and any(e.attrs["scale"] == "ext" for e in es)


def anchors(es, typ, scale="int"):
    return [e.anchor_at for e in es if e.type == typ and e.attrs["scale"] == scale]


def test_flat_top_ties_strict_left_nonstrict_right():
    # right tie (>=): the equal high after the candidate still confirms it
    b = bars_from([1.0, 1.1, 1.2, 1.2, 1.1], [0.9, 1.0, 1.1, 1.1, 1.0])
    assert anchors(evs(mini(), b)[0], "swing_high") == [b["ts_close"][2]]
    # left tie (strict >): an equal high BEFORE the candidate rejects it
    b = bars_from([1.2, 1.0, 1.2, 1.1, 1.0, 0.9], [1.1, 0.9, 1.1, 1.0, 0.9, 0.8])
    assert anchors(evs(mini(), b)[0], "swing_high") == []  # idx2 ties idx0 within n=2 -> no pivot
    # flat top of 3 equal highs: only the FIRST bar qualifies (the later ones tie on the left)
    b = bars_from([1.0, 1.1, 1.2, 1.2, 1.2, 1.1, 1.0], [0.9, 1.0, 1.1, 1.1, 1.1, 1.0, 0.9])
    assert anchors(evs(mini(), b)[0], "swing_high") == [b["ts_close"][2]]


def test_swing_low_mirror_tie():
    b = bars_from([1.2, 1.1, 1.0, 1.0, 1.1], [1.1, 1.0, 0.9, 0.9, 1.0])
    assert anchors(evs(mini(), b)[0], "swing_low") == [b["ts_close"][2]]
    b = bars_from([1.1, 1.2, 1.1, 1.2, 1.3, 1.4], [0.9, 1.1, 0.9, 1.0, 1.1, 1.2])
    assert anchors(evs(mini(), b)[0], "swing_low") == []  # idx2 ties idx0 on the left


def test_prev_opposite_is_protected_swing():
    bars = bars_from(H, L)
    es, _ = evs(mini(n_int=2), bars)
    hi = next(e for e in es if e.type == "swing_high" and e.attrs["scale"] == "int")
    lo = next(e for e in es if e.type == "swing_low" and e.attrs["scale"] == "int")
    assert hi.attrs["prev_opposite_id"] is None
    assert lo.attrs["prev_opposite_id"] == hi.event_id and lo.attrs["prev_opposite_price"] == 1.10
    assert lo.attrs["prev_same_id"] is None


def test_alternation_not_filtered_and_exposed():
    # two highs with no confirmed low between them
    h = [1.0, 1.1, 1.0, 0.99, 1.0, 1.1, 1.0, 0.99]
    l = [0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97]  # rising lows: never a swing low
    es, r = evs(mini(n_int=1, n_ext=6), bars_from(h, l))
    highs = [e for e in es if e.type == "swing_high" and e.attrs["scale"] == "int"]
    assert len(highs) == 2 and highs[1].attrs["prev_same_id"] == highs[0].event_id
    assert not any(s.state_updates for s in r.steps)
    f = r.features
    assert f["swing_int_same_run"].max() >= 2 and f["swing_int_last_type"].max() == 1


def test_features_hand_checked():
    bars = bars_from(H, L)
    _, r = evs(SwingPivots("M5", n_int=2, n_ext=4, atr_n=3), bars)
    f = r.features
    assert f.columns[0] == "ts_close" and len(set(f.columns)) == len(f.columns)
    assert all(c.startswith("swing_") for c in f.columns[1:])
    assert math.isnan(f["swing_int_last_high"][5]) and f["swing_int_last_high"][6] == 1.10
    assert f["swing_int_n_confirmed"][6] == 1 and f["swing_int_n_confirmed"][10] == 2
    assert f["swing_int_bars_since_high"][6] == 2 and f["swing_int_bars_since_high"][9] == 5
    assert f["swing_int_last_low"][10] == 0.99 and f["swing_int_last_type"][10] == -1
    # ATR(3) is read as ATR[t-1]: mid_c at idx 10 vs last_high 1.10
    atr_prev = 0.0  # recompute from ATR class independently
    from smc_ml.smc.indicators import ATR
    a = ATR(3)
    for row in bars.head(10).iter_rows(named=True):
        a.update(row["mid_h"], row["mid_l"], row["mid_c"])
    close10 = bars["mid_c"][10]
    assert f["swing_int_dist_high_atr"][10] == pytest.approx((1.10 - close10) / a.value)
    assert f["swing_int_dist_low_atr"][10] == pytest.approx((close10 - 0.99) / a.value)


def test_no_lookahead_at_anchor_bar_feature():
    _, r = evs(mini(), bars_from(H, L))
    assert math.isnan(r.features["swing_int_last_high"][4])  # the pivot bar itself shows nothing


def test_invalid_params():
    with pytest.raises(ValueError):
        SwingPivots("M5", n_int=0)


@pytest.mark.parametrize("kw,seed", [({}, 0), ({"n_int": 5, "n_ext": 21}, 4), ({"n_int": 1, "n_ext": 2}, 7)])
def test_contract_t1_t4_t5(kw, seed):
    assert_detector_contract(lambda: SwingPivots("M5", **kw), random_bars(400, seed=seed))
