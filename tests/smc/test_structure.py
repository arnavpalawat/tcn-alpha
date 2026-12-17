import math

import pytest

from tcn_alpha.smc.core import run_detector
from tcn_alpha.smc.displacement import Displacement
from tcn_alpha.smc.indicators import ATR
from tcn_alpha.smc.structure import MarketStructure
from tcn_alpha.smc.swings import SwingPivots
from tcn_alpha.smc.testing import assert_detector_contract, make_bars, random_bars

W = 0.0001  # wick padding around each close


def zig(turns, step=0.001, w=W):
    """(h, l, c) rows moving `step` per bar through the turning values; every turn is a clean fractal pivot."""
    rows, p = [], turns[0]
    for t in turns[1:]:
        k = round(abs(t - p) / step)
        for _ in range(k):
            p += step if t > p else -step
            rows.append((p + w, p - w, p))
    return rows


def bars(rows, pad=0):
    flat = [(1.1 + W, 1.1 - W, 1.1)] * pad
    return make_bars([(c, h, l, c) for h, l, c in flat + list(rows)])


def run(rows, n_int=2, n_ext=40, pad=0, **kw):
    b = bars(rows, pad)
    return run_detector(MarketStructure("M5", n_int=n_int, n_ext=n_ext, **kw), b), b


def evs(r, scale="int"):
    return [e for s in r.steps for e in s.events if e.attrs["scale"] == scale]


def row_of(b, ts):
    return b["ts_close"].to_list().index(ts)


# SH1=1.1101 SL1=1.1049 SH2=1.1181 SL2=1.1119 SH3=1.1251
UP = [1.100, 1.110, 1.105, 1.118, 1.112, 1.125]


def test_uptrend_bos_then_choch_flip_and_bear_bos():
    r, b = run(zig(UP + [1.100]))
    es = evs(r)
    assert [(e.type, e.direction) for e in es] == [("bos", 1), ("bos", 1), ("choch", -1), ("bos", -1)]
    first, second, choch, bear_bos = es
    assert first.price == pytest.approx(1.1101) and first.attrs["state_before"] == 0 and first.attrs["first_break"]
    assert first.attrs["state_after"] == 1 and first.attrs["break_idx"] == row_of(b, first.known_at)
    assert second.price == pytest.approx(1.1181) and second.attrs["state_before"] == 1 and not second.attrs["first_break"]
    assert choch.price == pytest.approx(1.1119)  # SL2 protected the latest high SH3 (SH3 is its leg's high)
    assert choch.attrs["state_before"] == 1 and choch.attrs["state_after"] == -1
    assert choch.attrs["protected_id"] == choch.attrs["level_id"]
    assert bear_bos.price == pytest.approx(1.1049) and bear_bos.attrs["state_before"] == -1
    for e in es:  # close breaks only; anchor_at is the swing's confirmation, pivot bar kept in attrs
        assert e.attrs["wick_only"] is False and e.known_at > e.anchor_at
        assert e.attrs["level_known_at"] == e.anchor_at.isoformat() and e.attrs["level_pivot_at"] < e.attrs["level_known_at"]
        assert e.attrs["broken_at"] == e.known_at.isoformat()
    f = r.features
    assert f["struct_int_state"].to_list()[row_of(b, choch.known_at)] == -1
    assert f["struct_int_state"].to_list()[row_of(b, choch.known_at) - 1] == 1


def test_each_level_broken_only_once_and_rebreak_hits_next_unbroken_level():
    r, _ = run(zig([1.100, 1.110, 1.105, 1.118, 1.112, 1.121, 1.115, 1.123, 1.117, 1.126]))
    es = evs(r)
    levels = [e.attrs["level_id"] for e in es]
    assert len(levels) == len(set(levels))
    sh2 = [e for e in es if e.price == pytest.approx(1.1181)]
    assert len(sh2) == 1  # re-closing above SH2 on the way to 1.123 breaks the newer unbroken 1.1211 instead
    assert any(e.price == pytest.approx(1.1211) for e in es)


def test_wick_through_protected_low_that_closes_back_is_not_choch():
    rows = zig(UP + [1.114])
    rows.append((1.1131, 1.1100, 1.1125))  # wicks below SL2 (1.1119), closes above it
    rows += zig([1.1125, 1.120])
    r, b = run(rows)
    es = evs(r)
    assert [e.type for e in es] == ["bos", "bos"]  # no CHoCH
    f = r.features
    i = len(zig(UP + [1.114]))
    assert f["struct_int_wick_through_protected"][i] == 1 and f["struct_int_wick_through_dn"][i] == 1
    assert f["struct_int_state"][i] == 1 and f["struct_int_choch"].sum() == 0
    assert f["struct_int_wick_through_protected"].sum() == 1
    # the level survives the wick: a later CLOSE below it is the CHoCH
    r2, _ = run(rows + zig([1.120, 1.108]))
    assert [e.type for e in evs(r2)][-1] == "choch"


def test_same_bar_swing_confirmation_defines_protected_level():
    # SH3 (1.125) is confirmed on the last bar, whose close (1.108) is below SL2 (1.1119) but above SL1 (1.1049).
    # SL1 protected the previously latest high SH2; only the swing confirmed on this very bar makes SL2 protected.
    rows = zig(UP) + [(1.1171, 1.1149, 1.116), (1.1091, 1.1069, 1.108)]
    r, b = run(rows)
    last = evs(r)[-1]
    assert last.type == "choch" and last.known_at == b["ts_close"][-1] and last.price == pytest.approx(1.1119)
    sw = [e for s in run_detector(SwingPivots("M5", n_int=2, n_ext=40), b).steps
          for e in s.events if e.attrs["scale"] == "int" and e.type == "swing_high"]
    assert sw[-1].price == pytest.approx(1.1251) and sw[-1].known_at == last.known_at
    # one bar earlier the protected low is still SL1 and the close (1.116) is far above it: no break yet
    assert r.features["struct_int_dist_protected_atr"].to_list()[-2] > 0


def test_scales_are_independent():
    # 1.112 -> 1.106 -> 1.114: the 3-bar dip is a pivot pair for n=2 but not for n=4 (price is back above within 4 bars)
    closes = [1.100, 1.104, 1.108, 1.112, 1.109, 1.106, 1.114, 1.118, 1.122, 1.126, 1.123, 1.120, 1.128, 1.132, 1.136,
              1.140, 1.130, 1.120, 1.110, 1.100, 1.090, 1.080]
    path = [(c + W, c - W, c) for c in closes]
    a, _ = run(path, n_int=2, n_ext=4)
    c, _ = run(path, n_int=2, n_ext=6)
    assert evs(a, "int")
    key = lambda r, s: [(e.event_id, e.type, tuple(sorted(e.attrs.items()))) for e in evs(r, s)]
    assert key(a, "int") == key(c, "int")  # changing n_ext never touches the int scale
    for col in (c_ for c_ in a.features.columns if c_.startswith("struct_int_")):
        assert a.features[col].to_list() == pytest.approx(c.features[col].to_list(), nan_ok=True), col
    # the coarse scale sees no pivots (hence no state) in the same bars where the fine scale is already trending
    assert not evs(a, "ext") and set(a.features["struct_ext_state"].to_list()) == {0}
    assert set(a.features["struct_int_state"].to_list()) > {0}


def test_margin_and_displacement_attrs_use_atr_before_the_break_bar():
    rows = zig(UP + [1.100])
    r, b = run(rows, pad=14)
    atr, margins = ATR(14), {}
    for i, row in enumerate(b.iter_rows(named=True)):
        margins[i] = atr.value
        atr.update(row["mid_h"], row["mid_l"], row["mid_c"])
    disp = run_detector(Displacement("M5"), b).features
    for e in evs(r):
        i = e.attrs["break_idx"]
        assert e.attrs["break_margin_atr"] == pytest.approx(abs(b["mid_c"][i] - e.price) / margins[i])
        assert e.attrs["disp_score"] == pytest.approx(disp["disp_score"][i])
        assert e.attrs["disp"] == bool(disp["disp"][i])
    # during ATR warmup (no padding, breaks before bar 14) the margin is None, never a partial-data number
    r0, _ = run(zig([1.100, 1.108, 1.104, 1.112]), pad=0)
    assert evs(r0) and all(e.attrs["break_margin_atr"] is None for e in evs(r0) if e.attrs["break_idx"] < 14)


def test_features_state_seq_state_and_bars_since():
    r, b = run(zig(UP + [1.100]), pad=14)
    f = r.features
    choch = [e for e in evs(r) if e.type == "choch"][0]
    i = choch.attrs["break_idx"]
    assert f["struct_int_state"][i] == -1
    assert f["struct_int_seq_state"][i] == 1  # convention A still bullish (higher highs/lows); B has flipped
    assert f["struct_int_bars_since_choch"][i] == 0 and f["struct_int_bars_since_choch"][i + 2] == 2
    assert f["struct_int_bars_since_bos"][i] == i - [e for e in evs(r) if e.type == "bos"][1].attrs["break_idx"]
    assert math.isnan(f["struct_int_bars_since_choch"][0]) and f["struct_int_state"][0] == 0
    assert f["struct_int_choch"][i] == -1 and f["struct_int_bos"][i] == 0
    # distance to the last unbroken high is positive whenever one exists
    d = f["struct_int_dist_high_atr"].drop_nans()
    assert len(d) and (d > 0).all()
    assert (f["struct_int_dist_low_atr"].drop_nans() > 0).all()
    assert len({c for c in f.columns if c.startswith("struct_")}) == len([c for c in f.columns if c.startswith("struct_")])


def test_contract_t1_t4_t5():
    assert_detector_contract(lambda: MarketStructure("M5"), random_bars(400, seed=0))
    assert_detector_contract(lambda: MarketStructure("M5", n_int=2, n_ext=6, disp_params={"m": 1.0}), random_bars(300, seed=9))


def mirror(rows):
    return [(2.2 - l, 2.2 - h, 2.2 - c) for h, l, c in rows]


def prot_prices(rows, scale="int"):
    det = MarketStructure("M5", n_int=2, n_ext=40)
    out = []
    for bar in bars(rows).iter_rows(named=True):
        det.update(bar)
        p = det.scales[scale].protected()
        out.append(p.price if p else None)
    return out, det


@pytest.mark.parametrize("flip", [False, True], ids=["bear_choch", "bull_choch_mirrored"])
def test_failed_choch_fires_back_before_a_new_swing_confirms(flip):
    sgn = -1 if flip else 1
    rows = zig(UP + [1.111]) + [(1.1262, 1.1100, 1.1260)]  # reclaims the top on the very next bar
    rows = mirror(rows) if flip else rows
    r, b = run(rows)
    es = evs(r)
    assert [(e.type, e.direction) for e in es[-2:]] == [("choch", -sgn), ("choch", sgn)]
    first, back = es[-2:]
    assert back.price == pytest.approx(1.1251 if not flip else 2.2 - 1.1251)  # the prior-trend extreme
    assert back.attrs["protected_is_extreme"] and not first.attrs["protected_is_extreme"]
    assert back.attrs["state_before"] == -sgn and back.attrs["state_after"] == sgn
    assert r.features["struct_int_state"].to_list()[-2:] == [-sgn, sgn]


@pytest.mark.parametrize("flip", [False, True], ids=["bear", "bull_mirrored"])
def test_extreme_protects_until_a_new_swing_confirms_then_normal_rule(flip):
    # CHoCH at 1.111, lower high 1.116 (SH4), new low 1.100; top (SH3) is 1.1251
    rows = zig(UP + [1.111, 1.116, 1.100, 1.120])
    rows = mirror(rows) if flip else rows
    m = (lambda x: 2.2 - x) if flip else (lambda x: x)
    prot, det = prot_prices(rows)
    r, b = run(rows)
    choch = [e for e in evs(r) if e.type == "choch"]
    i0 = choch[0].attrs["break_idx"]
    assert prot[i0] == pytest.approx(m(1.1251))  # extreme right after the CHoCH
    assert prot[i0 + 1] == pytest.approx(m(1.1251))  # still before any new low is confirmed
    # after the 1.100 low confirms its origin (the lower high 1.1161) is the protected level, not the old top
    j = rows.index(min(rows, key=lambda x: x[1]) if not flip else max(rows, key=lambda x: x[0]))
    assert prot[j + 2] == pytest.approx(m(1.1161))
    assert (choch[1].type, choch[1].direction) == ("choch", -1 if flip else 1)
    assert choch[1].price == pytest.approx(m(1.1161)) and not choch[1].attrs["protected_is_extreme"]
