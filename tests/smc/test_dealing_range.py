import math

import pytest

from tcn_alpha.smc.core import run_detector
from tcn_alpha.smc.dealing_range import FEATURES, DealingRange
from tcn_alpha.smc.testing import assert_detector_contract, make_bars, random_bars

# Base (same shape as test_swings): int n=2 gives a swing high 1.10 (anchor 4, known 6) and a swing low 0.99
# (anchor 8, known 10), so the range [0.99, 1.10] forms at idx 10.
H = [1.01, 1.02, 1.03, 1.04, 1.10, 1.04, 1.03, 1.02, 1.01, 1.02, 1.03]
L = [h - 0.005 for h in H]
L[8] = 0.99


def det():
    return DealingRange("M5", scale="int", n_int=2, n_ext=4, atr_n=3)


def build(highs, lows, closes=None):
    closes = closes or [(h + l) / 2 for h, l in zip(highs, lows)]
    return make_bars([((h + l) / 2, h, l, c) for h, l, c in zip(highs, lows, closes)])


def run(highs, lows, closes=None, d=None):
    bars = build(highs, lows, closes)
    r = run_detector(d or det(), bars)
    return bars, r, [e for s in r.steps for e in s.events], [u for s in r.steps for u in s.state_updates]


def with_close(c):
    return [(h + l) / 2 for h, l in zip(H, L)][:-1] + [c]


def test_range_forms_once_high_and_low_confirmed():
    bars, r, es, _ = run(H, L)
    assert len(es) == 1
    e = es[0]
    assert e.type == "dealing_range" and (e.top, e.bottom) == (1.10, 0.99)
    assert e.known_at == bars["ts_close"][10] and e.anchor_at == bars["ts_close"][8]
    assert e.attrs["scale"] == "int" and e.attrs["high_price"] == 1.10 and e.attrs["low_price"] == 0.99
    f = r.features
    assert f.columns[1:] == list(FEATURES) and all(c.startswith("dr_") for c in f.columns[1:])
    for c in FEATURES:  # high known at idx 6 but no low until idx 10: everything NaN before the range exists
        assert all(math.isnan(v) for v in f[c][:10]), c
    assert f["dr_bars_since_range_change"][10] == 0 and not math.isnan(f["dr_pd_pos"][10])


@pytest.mark.parametrize("close,pd,clipped,inside", [
    (0.99, 0.0, 0.0, 1.0), (1.045, 0.5, 0.5, 1.0), (1.10, 1.0, 1.0, 1.0),
    (1.21, 2.0, 1.0, 0.0), (0.88, -1.0, 0.0, 0.0)])
def test_pd_pos_at_low_eq_high_and_beyond(close, pd, clipped, inside):
    _, r, _, _ = run(H, L, with_close(close))
    f = r.features
    assert f["dr_pd_pos"][10] == pytest.approx(pd) and f["dr_pd_pos_clipped"][10] == pytest.approx(clipped)
    assert f["dr_in_range"][10] == inside


def test_atr_scaled_features_use_prior_atr():
    from tcn_alpha.smc.indicators import ATR
    bars, r, _, _ = run(H, L, with_close(1.06))
    a = ATR(3)
    for row in bars.head(10).iter_rows(named=True):
        a.update(row["mid_h"], row["mid_l"], row["mid_c"])
    f = r.features
    assert f["dr_range_atr"][10] == pytest.approx(0.11 / a.value)
    assert f["dr_dist_eq_atr"][10] == pytest.approx((1.06 - 1.045) / a.value)


def tail(highs):
    return H + highs, L + [h - 0.005 for h in highs]


def test_supersession_emits_ended_at_and_new_range():
    h, l = tail([1.04, 1.05, 1.12, 1.06, 1.05, 1.05])  # idx 11..16: swing high 1.12 at 13, known at 15
    bars, r, es, ups = run(h, l)
    ts = bars["ts_close"]
    assert [(e.top, e.bottom, e.known_at) for e in es] == [(1.10, 0.99, ts[10]), (1.12, 0.99, ts[15])]
    assert len(ups) == 1 and ups[0].event_id == es[0].event_id
    assert ups[0].known_at == ts[15] and ups[0].changes == {"ended_at": ts[15]}
    assert es[1].event_id != es[0].event_id and es[1].anchor_at == ts[13]
    f = r.features
    assert f["dr_bars_since_range_change"][15] == 0 and f["dr_bars_since_range_change"][16] == 1
    assert f["dr_bars_since_range_change"][14] == 4


def test_retracement_depth_up_leg_after_low():
    # latest pivot is the low (0.99): current leg runs up; running high since confirmation (idx 10) drives depth
    h, l = tail([1.04, 1.05])
    _, r, _, _ = run(h, l)
    f = r.features
    assert f["dr_leg_dir"][10] == 1
    assert f["dr_retracement_depth"][10] == pytest.approx((1.03 - 0.99) / 0.11)
    assert f["dr_retracement_depth"][12] == pytest.approx((1.05 - 0.99) / 0.11)


def test_retracement_depth_down_leg_after_high_and_beyond_origin():
    h, l = tail([1.04, 1.05, 1.12, 1.06, 1.05, 1.05, 1.05])
    l[16], l[17] = 1.00, 0.95
    closes = [(a + b) / 2 for a, b in zip(h, l)]
    closes[17] = 0.96  # closes below the range low
    _, r, _, _ = run(h, l, closes)
    f = r.features
    assert f["dr_leg_dir"][15] == -1 and f["dr_leg_dir"][14] == 1
    assert f["dr_retracement_depth"][15] == pytest.approx((1.12 - l[15]) / 0.13)
    assert f["dr_retracement_depth"][16] == pytest.approx((1.12 - 1.00) / 0.13)
    assert f["dr_retracement_depth"][17] == pytest.approx((1.12 - 0.95) / 0.13) and f["dr_retracement_depth"][17] > 1
    assert f["dr_pd_pos"][17] == pytest.approx((0.96 - 0.99) / 0.13) and f["dr_pd_pos_clipped"][17] == 0.0 and f["dr_in_range"][17] == 0.0


def test_no_leakage_unconfirmed_extreme_does_not_move_range():
    h, l = tail([1.30, 1.04, 1.03, 1.02])  # idx 11 spikes to 1.30; confirmed only at idx 13
    bars, r, es, ups = run(h, l)
    ts, f = bars["ts_close"], r.features
    assert [e.known_at for e in es] == [ts[10], ts[13]] and es[1].top == 1.30 and es[1].anchor_at == ts[11]
    for i in (11, 12):  # extreme moved, pivot not confirmed: same range, same width, no new event
        assert not r.steps[i].events and not r.steps[i].state_updates
        assert f["dr_bars_since_range_change"][i] == i - 10
        assert f["dr_pd_pos"][i] == pytest.approx((bars["mid_c"][i] - 0.99) / 0.11)
    assert f["dr_retracement_depth"][11] > 1  # running extreme is allowed to move; the range is not
    assert f["dr_pd_pos"][13] == pytest.approx((bars["mid_c"][13] - 0.99) / 0.31)


def test_newer_low_above_older_high_is_invalid_then_recovers():
    hh = [0.95, 0.96, 1.00, 0.96, 0.95, 1.12, 1.13, 1.14, 1.15, 1.16, 1.10, 1.09]
    ll = [0.94, 0.95, 0.99, 0.95, 0.93, 1.10, 1.08, 1.05, 1.08, 1.10, 1.09, 1.08]
    bars, r, es, ups = run(hh, ll)
    ts, f = bars["ts_close"], r.features
    assert [(e.top, e.bottom, e.known_at) for e in es][0] == (1.00, 0.93, ts[6])
    assert len(es) == 2 and (es[1].top, es[1].bottom) == (1.16, 1.05) and es[1].known_at == ts[11]
    # low 1.05 (known idx 9) > high 1.00: range ends and nothing replaces it until the new high at idx 11
    assert len(ups) == 1 and ups[0].event_id == es[0].event_id and ups[0].known_at == ts[9]
    assert ups[0].changes == {"ended_at": ts[9]}
    for i in (9, 10):
        assert all(math.isnan(f[c][i]) for c in FEATURES)
    assert not math.isnan(f["dr_pd_pos"][11])


def test_scale_is_parameterised():
    bars = random_bars(600, seed=2)
    ext = run_detector(DealingRange("M5"), bars)
    inner = run_detector(DealingRange("M5", scale="int"), bars)
    ee = [e for s in ext.steps for e in s.events]
    ie = [e for s in inner.steps for e in s.events]
    assert ee and len(ie) > len(ee)
    assert {e.attrs["n"] for e in ee} == {15} and {e.attrs["n"] for e in ie} == {3}
    with pytest.raises(ValueError):
        DealingRange("M5", scale="mid")


@pytest.mark.parametrize("kw,seed", [({}, 0), ({"scale": "int"}, 4)])
def test_contract_t1_t4_t5(kw, seed):
    assert_detector_contract(lambda: DealingRange("M5", **kw), random_bars(400, seed=seed))


# ------------------------------------------------------------------ depth is measured from the PIVOT bar
LEG = [(1.105, 1.100), (1.104, 1.099), (1.103, 1.095), (1.106, 1.098), (1.108, 1.100),
       (1.115, 1.106), (1.125, 1.114), (1.118, 1.097), (1.124, 1.120), (1.123, 1.119)]


@pytest.mark.parametrize("scale,kw", [("int", {"n_int": 2, "n_ext": 50}), ("ext", {"n_int": 50, "n_ext": 2})])
def test_retracement_depth_counts_bars_between_pivot_and_confirmation(scale, kw):
    # swing high 1.125 (anchor row 6) confirms at row 8; the leg already fell to 1.097 on row 7, before confirmation.
    bars = make_bars([((h + l) / 2, h, l, (h + l) / 2) for h, l in LEG])
    f = run_detector(DealingRange("M5", scale=scale, **kw), bars).features
    assert f["dr_leg_dir"][8] == -1
    assert f["dr_retracement_depth"][8] == pytest.approx((1.125 - 1.097) / (1.125 - 1.095))  # not 0.167 (row 8 only)
    assert f["dr_retracement_depth"][8] > 0.9
    # the low 1.097 / pivot-bar extremes do not leak backwards: nothing exists before the range does
    assert all(math.isnan(f["dr_retracement_depth"][i]) for i in range(8))
    # a later low pivot restarts the leg from ITS pivot bar (row 7, low 1.097 confirms at row 9)
    assert f["dr_leg_dir"][9] == 1 and f["dr_retracement_depth"][9] == pytest.approx((1.124 - 1.097) / (1.125 - 1.097))
