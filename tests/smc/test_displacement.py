import math

import pytest

from tcn_alpha.smc.core import run_detector
from tcn_alpha.smc.displacement import Displacement
from tcn_alpha.smc.testing import assert_detector_contract, make_bars, random_bars

BASE = [(1.1000, 1.1005, 1.0995, 1.1000)] * 14  # TR = 0.0010 every bar -> ATR(14) = 0.0010 after bar 14


def feats(extra, **kw):
    return run_detector(Displacement("M5", **kw), make_bars(BASE + extra)).features


def test_bull_displacement_hand_checked():
    f = feats([(1.1000, 1.1018, 1.0999, 1.1016)])  # body .0016 >= .0015, range .0019, ratio .842
    row = f.row(14, named=True)
    assert row["disp"] == 1 and row["disp_dir"] == 1
    assert row["disp_score"] == pytest.approx(1.6)
    r = run_detector(Displacement("M5"), make_bars(BASE + [(1.1000, 1.1018, 1.0999, 1.1016)]))
    (e,) = r.events.iter_rows(named=True)
    assert e["direction"] == 1 and e["known_at"] == e["anchor_at"] and e["top"] == 1.1018 and e["bottom"] == 1.0999


def test_bear_displacement_and_threshold_edges():
    r = feats([(1.1000, 1.1001, 1.0980, 1.0984)]).row(14, named=True)  # body .0016 down, ratio .762
    assert r["disp"] == 1 and r["disp_dir"] == -1
    assert feats([(1.1000, 1.1017, 1.0999, 1.1014)])["disp"][14] == 0  # body .0014 < .0015
    assert feats([(1.1000, 1.1030, 1.0990, 1.1017)])["disp"][14] == 0  # ratio .425 < .6
    assert feats([(1.1000, 1.1000, 1.1000, 1.1000)])["disp"][14] == 0  # zero range, no division error


def test_uses_atr_before_current_bar():
    # a huge bar must be scored against ATR[t-1] (0.001), not an ATR that already absorbed it
    f = feats([(1.1000, 1.1100, 1.1000, 1.1100)])
    assert f["disp_score"][14] == pytest.approx(10.0)


def test_warmup_is_silent():
    f = run_detector(Displacement("M5"), make_bars([(1.1, 1.12, 1.1, 1.12)] * 14)).features
    assert f["disp"].sum() == 0 and all(math.isnan(x) for x in f["disp_score"])


def test_params_change_outcome():
    bar = [(1.1000, 1.1017, 1.0999, 1.1014)]
    assert feats(bar, m=1.3)["disp"][14] == 1


def test_disp_move_run_of_small_same_direction_bars():
    up = [(1.1000, 1.1010, 1.0999, 1.1009), (1.1009, 1.1019, 1.1008, 1.1018), (1.1018, 1.1028, 1.1017, 1.1027)]
    f = feats(up)
    assert f["disp"][14:].sum() == 0  # each body .0009 < 1.5*ATR
    assert f["disp_move"][14:].to_list() == [0, 0, 1]  # .0009, .0018, .0027 >= 2*ATR(.002)
    f2 = feats(up, j=2)
    assert f2["disp_move"][16] == 0  # window of 2 bars: .0018 < .002
    f3 = feats(up[:2] + [(1.1018, 1.1019, 1.1008, 1.1010)])  # reversal breaks the run
    assert f3["disp_move"][16] == 0


def test_fvg_hook_sets_move():
    f = feats([(1.1, 1.1001, 1.0999, 1.1)], fvg_hook=lambda bar: True)
    assert f["disp_move"][14] == 1


def test_spread_flag_p90_prior_window_only():
    ohlc = [(1.1, 1.1005, 1.0995, 1.1)] * 61
    sp = [0.0001] * 60 + [0.0005]
    f = run_detector(Displacement("M5"), make_bars(ohlc, spread=sp)).features
    assert f["spread_flag"].to_list() == [0] * 60 + [1]
    # same wide spread but within the first 50 bars: not enough history -> no flag
    f = run_detector(Displacement("M5"), make_bars(ohlc, spread=[0.0005] + [0.0001] * 60)).features
    assert f["spread_flag"][0] == 0


def test_contract_t1_t4_t5():
    assert_detector_contract(lambda: Displacement("M5"), random_bars(400, seed=0))
    assert_detector_contract(lambda: Displacement("M5", m=1.0, r=0.5), random_bars(300, seed=9))


# ---- exact boundaries on dyadic prices: every TR / ATR / body is exactly representable, so == is exact
U = 2.0 ** -10  # ATR(14) of the bars below, exactly
DY = [(1.0, 1.0 + U / 2, 1.0 - U / 2, 1.0)] * 14


def dfeats(extra, **kw):
    return run_detector(Displacement("M5", **kw), make_bars(DY + extra)).features


def test_dyadic_atr_is_exact():
    assert dfeats([(1.0, 1.0 + 2 * U, 1.0, 1.0 + 2 * U)])["disp_score"][14] == 2.0  # body 2U / ATR U


def test_body_boundary_is_inclusive_m_times_atr():
    body = 1.5 * U  # == m*ATR exactly; range == body (ratio 1)
    assert dfeats([(1.0, 1.0 + body, 1.0, 1.0 + body)])["disp"][14] == 1
    below = body - 2.0 ** -40
    assert dfeats([(1.0, 1.0 + below, 1.0, 1.0 + below)])["disp"][14] == 0


def test_body_range_ratio_boundary_is_inclusive_r():
    body = 1.5 * U
    bar = [(1.0, 1.0 + body + U / 2, 1.0, 1.0 + body)]  # range 2U -> ratio exactly 0.75
    assert dfeats(bar, r=0.75)["disp"][14] == 1
    assert dfeats(bar, r=0.75 + 1e-12)["disp"][14] == 0


def test_disp_move_boundary_is_inclusive_move_mult_times_atr():
    up = [(1.0, 1.0 + U, 1.0, 1.0 + U), (1.0 + U, 1.0 + 2 * U, 1.0 + U, 1.0 + 2 * U)]  # bodies U, U; ATR stays U
    f = dfeats(up)
    assert f["disp"][14:].sum() == 0 and f["disp_move"][14:].to_list() == [0, 1]  # run 2U == 2.0*ATR exactly
    assert dfeats(up, move_mult=2.0 + 1e-9)["disp_move"][15] == 0


def test_spread_flag_percentile_excludes_current_bar():
    # 50 prior spreads: 45 x 1e-4, 5 x 5e-4 -> prior p90 = 1e-4. A 3e-4 bar flags; had it been in its own sample
    # the p90 index would shift to 3e-4 itself and it would not.
    ohlc = [(1.1, 1.1005, 1.0995, 1.1)] * 51
    sp = [0.0001] * 45 + [0.0005] * 5 + [0.0003]
    assert run_detector(Displacement("M5"), make_bars(ohlc, spread=sp)).features["spread_flag"][50] == 1
