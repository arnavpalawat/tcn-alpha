"""Hand-built synthetic bars -> exactly one long (and its mirror short) setup, the negative cases, slices, causality.

Prices in the helpers are PIPS above 1.1000 (so the round level 1.1000 is p=0 and 1.1050 is p=50). The short path is
the exact mirror p -> 50 - p, so it sweeps the round 1.1050 above, targets the round 1.1000 below, and uses the
same clock. HTF structure (S0) is a pure feature read, so tests stub that one column on a real `run_inputs`
result; every other stage runs on the real detectors.
"""

import datetime as dt
import json

import polars as pl
import pytest

from tcn_alpha.labels.setups import DROP_REASONS, SetupParams, generate_setups, generate_setups_ex, run_inputs
from tcn_alpha.smc.testing import make_bars, random_bars

UTC = dt.timezone.utc
START = dt.datetime(2024, 1, 2, 5, 0, tzinfo=UTC)  # 00:00 NY; S1 at 08:50 UTC (London KZ), S4 at 09:45 UTC
HTF = "htf_H1_int_state"
FAST = dict(s1_groups=("round",), tp_groups=("round",), warmup_days=0)  # one level group, so exactly one S1


def seg(closes, o, wick=0.5):
    out = []
    for c in closes:
        out.append((o, max(o, c) + wick, min(o, c) - wick, c))
        o = c
    return out


def long_path(sweep_close=1, rally=(7, 14, 21)):
    p = seg([35.5, 34.5] * 10, 35)  # 0-19 ATR seed
    p += seg([33, 31, 29, 27, 25, 23], 34.5)  # 20-25 down leg
    p += seg([24, 25, 26, 25, 24], 23)  # 26-30
    p += seg([22, 20, 18, 16, 14, 12], 24)  # 31-36 breaks the swing low -> bear state
    p += seg([13, 14, 15, 14, 13], 12)  # 37-41 (swing high ~15.5 is the protected level)
    p += seg([10, 8, 5, 2], 13)  # 42-45
    p += [(2, 2.5, -4, sweep_close)]  # 46 sweeps the round 1.1000 (wick), closes back above it
    p += seg(list(rally), sweep_close)  # 47-49 displacement; 49 closes above 15.5 = CHoCH_bull
    p += seg([20, 18, 15, 12, 9, 6, 3, 1], rally[-1])  # 50-57 pull back into the OB (top 2.5): touch at idx 57
    p += seg([5, 8, 10], 1)
    return p


def mirror(path):
    return [(50 - o, 50 - l, 50 - h, 50 - c) for o, h, l, c in path]


def bars_of(path, start=START):
    return make_bars([tuple(1.1 + x * 1e-4 for x in b) for b in path], start=start)


NO_EVENTS = pl.DataFrame(schema={"ts": pl.Datetime("us", "UTC"), "event": pl.String, "scheduled": pl.Boolean})


def suite(bars, htf=1, news=None):
    r = run_inputs(bars, "M5", NO_EVENTS if news is None else news)  # empty calendar: block_news needs one
    r.features = r.features.with_columns(pl.lit(htf).cast(pl.Int64).alias(HTF))
    return r


def run(path, htf=1, start=START, news=None, **kw):
    b = bars_of(path, start)
    return generate_setups_ex(b, "M5", SetupParams(**{**FAST, **kw}), suite=suite(b, htf, news))


@pytest.fixture(scope="module")
def long_res():
    return run(long_path())


@pytest.fixture(scope="module")
def short_res():
    return run(mirror(long_path()), htf=-1)


# ----------------------------------------------------------------------------- params
def test_params_roundtrip_and_validation():
    p = SetupParams(W1=8, s1_groups=("round", "pd"))
    d = p.as_dict()
    assert d["W1"] == 8 and d["W2"] == 24 and d["s1_groups"] == ["round", "pd"]
    assert p.trial_key() == SetupParams(W1=8, s1_groups=("round", "pd")).trial_key() != SetupParams().trial_key()
    for bad in ({"W1": 0}, {"sl_mode": "x"}, {"killzones": ("nope",)}, {"use_ob": False, "use_fvg": False}):
        with pytest.raises(ValueError):
            SetupParams(**bad)


def test_run_inputs_has_every_detector_and_session_features():
    res = run_inputs(random_bars(120, seed=1), "M5")
    assert res.features.height == 120 and res.events.height > 0
    assert {HTF, "sess_kz_london", "sess_in_rollover"} <= set(res.features.columns)


# ----------------------------------------------------------------------------- the two positive cases
def test_exactly_one_long(long_res):
    df = long_res.candidates
    assert df.height == 1 and long_res.drops == {}
    r = df.row(0, named=True)
    ts = lambda hm: dt.datetime(2024, 1, 2, int(hm[:2]), int(hm[3:]), tzinfo=UTC)
    assert r["direction"] == 1 and r["tf"] == "M5" and r["sweep_group"] == "round" and r["killzone"] == "london"
    assert (r["s1_at"], r["s2_at"], r["s3_at"], r["s4_at"]) == (ts("08:50"), ts("09:05"), ts("09:10"), ts("09:45"))
    assert r["s0_at"] == START and r["known_at"] == r["s4_at"]
    assert r["s1_event_id"].startswith("swp:M5:reg:M5:round") and r["s2_event_id"].startswith("structure:M5:int:choch")
    assert r["zone_type"] == "ob" and r["s3_event_id"].startswith("ob:M5:int:")
    assert r["zone_top"] == pytest.approx(1.10025) and r["zone_bottom"] == pytest.approx(1.0996)  # the sweep candle
    assert r["entry_ref"] == pytest.approx(1.1001)  # mid close at S4
    assert r["sl"] == pytest.approx(1.0996 - 1e-4)  # sweep extreme (mid low) minus 1 pip buffer
    assert r["tp"] == pytest.approx(1.1050)  # nearest unswept BSL round level
    assert r["rr"] == pytest.approx((1.1050 - 1.1001) / (1.1001 - 1.0995))
    assert r["warmup"] is False


def test_exactly_one_short_is_the_mirror(long_res, short_res):
    a, b = long_res.candidates.row(0, named=True), short_res.candidates.row(0, named=True)
    assert b["direction"] == -1 and short_res.candidates.height == 1
    for k in ("s0_at", "s1_at", "s2_at", "s3_at", "s4_at", "known_at", "zone_type", "killzone", "sweep_group"):
        assert a[k] == b[k], k
    assert b["entry_ref"] == pytest.approx(1.1050 - (a["entry_ref"] - 1.1000))
    assert b["sl"] == pytest.approx(1.1050 - (a["sl"] - 1.1000)) and b["tp"] == pytest.approx(1.1000)
    assert b["zone_top"] == pytest.approx(1.1050 - (a["zone_bottom"] - 1.1000))
    assert b["rr"] == pytest.approx(a["rr"]) and b["s2_event_id"].startswith("structure:M5:int:choch")


def test_output_contract(long_res):
    df = long_res.candidates
    assert df.columns == ["candidate_id", "known_at", "tf", "direction", "entry_ref", "sl", "tp", "s0_at", "s1_at", "s2_at",
                          "s3_at", "s4_at", "s1_event_id", "s2_event_id", "s3_event_id", "zone_top", "zone_bottom",
                          "zone_type", "sweep_group", "killzone", "rr", "slice_crt", "slice_silver_bullet",
                          "slice_2022_model", "slice_unicorn", "slice_amd", "warmup"]
    assert df.schema["known_at"] == pl.Datetime("us", "UTC") and df.schema["direction"] == pl.Int8
    again = run(long_path()).candidates
    assert again["candidate_id"].to_list() == df["candidate_id"].to_list()  # deterministic


def test_stage_order_and_known_at_is_s4(long_res, short_res):
    for df in (long_res.candidates, short_res.candidates):
        r = df.row(0, named=True)
        assert r["s0_at"] <= r["s1_at"] < r["s2_at"] <= r["s3_at"] < r["s4_at"] == r["known_at"]


def test_generate_setups_returns_the_frame_and_funnel_counts(long_res):
    b = bars_of(long_path())
    assert generate_setups(b, "M5", SetupParams(**FAST), suite=suite(b)).equals(long_res.candidates)
    assert long_res.funnel["s1"] == 1 and long_res.funnel["s2"] == 1 and long_res.funnel["s3"] == 1
    assert long_res.funnel["candidates"] == 1 and long_res.funnel["s1:round"] == 1

# ----------------------------------------------------------------------------- must NOT produce a candidate
def test_sweep_without_choch():
    res = run(long_path(rally=(2.5, 3, 3.5))[:50] + seg([3, 2.5, 3, 4, 3, 4, 3, 2, 3], 3.5))
    assert res.candidates.height == 0 and res.funnel["s1"] == 1 and res.funnel["s2"] == 0


def test_choch_outside_w1(long_res):
    res = run(long_path(), W1=2)  # CHoCH is 3 bars after the sweep
    assert res.candidates.height == 0 and res.funnel["s2_without_s1"] >= 1
    assert run(long_path(), W1=3).candidates.height == 1  # boundary: exactly W1 bars is still in


def test_no_return_within_w2():
    res = run(long_path(), W2=6)  # S3 at idx 50, the touch is 7 bars later (idx 57)
    assert res.candidates.height == 0 and res.funnel["s4_expired"] == 1
    assert run(long_path(), W2=7).candidates.height == 1  # boundary


def test_no_return_at_all():
    res = run(long_path()[:50] + seg([22, 23, 24, 25, 26, 27, 28, 29], 21))
    assert res.candidates.height == 0


def test_return_outside_killzone():
    late = dt.datetime(2024, 1, 2, 18, 0, tzinfo=UTC)  # S4 lands at 22:35 UTC = 17:35 NY, no killzone
    res = run(long_path(), start=late)
    assert res.candidates.height == 0 and res.funnel["s4_touch_gated:killzone"] >= 1
    assert run(long_path(), start=late, killzones=("london", "ny_am", "london_close", "ny_pm", "asia")).candidates.height == 0
    assert run(long_path(), killzones=("ny_am",)).candidates.height == 0  # London entry, NY-AM-only config


def test_return_inside_news_blackout():
    ev = pl.DataFrame({"ts": [dt.datetime(2024, 1, 2, 10, 0, tzinfo=UTC)], "event": ["NFP"], "scheduled": [True]},
                      schema={"ts": pl.Datetime("us", "UTC"), "event": pl.String, "scheduled": pl.Boolean})
    blocked = run(long_path(), news=ev)  # default tier blocks 15 min before: the 09:45 touch is 15 min before 10:00
    assert blocked.candidates.height == 0 and blocked.funnel["s4_touch_gated:news_blackout"] >= 1
    assert run(long_path(), news=ev, block_news=False).candidates.height == 1
    assert run(long_path(), news=ev.with_columns(ts=pl.lit(dt.datetime(2024, 1, 2, 14, 0, tzinfo=UTC)))).candidates.height == 1


def test_tp_with_no_unswept_opposing_level():
    res = run(long_path(), tp_groups=("pd",))  # no previous-day level exists in a 1-day stream
    assert res.candidates.height == 0 and res.drops == {"tp_no_level": 1}
    swept = long_path()[:50] + seg([40, 53, 52, 30, 12, 3, 1], 21)  # takes out the round 1.1050 before the return
    r2 = run(swept)
    assert r2.candidates.height == 1 and r2.candidates["tp"][0] == pytest.approx(1.1100)  # nearest UNSWEPT, skips 1.1050
    assert run(swept, tp_groups=("round",), min_rr=1000.0).drops == {"rr_below_min": 1}
    assert set(r2.drops) <= set(DROP_REASONS)


def test_sl_wrong_side_and_min_rr_are_dropped_and_counted():
    res = run(long_path(), min_rr=50.0)
    assert res.candidates.height == 0 and res.drops == {"rr_below_min": 1}
    res = run(long_path(), sl_mode="zone", sl_buffer_pips=-30.0)  # absurd buffer pushes the stop above entry
    assert res.candidates.height == 0 and res.drops == {"sl_wrong_side": 1}


def test_htf_misaligned_blocks_s1():
    res = run(long_path(), htf=-1)
    assert res.candidates.height == 0 and res.funnel["s1_rejected:htf"] == 1
    assert run(long_path(), htf=0).candidates.height == 0


# ----------------------------------------------------------------------------- warm-up and sweep-group split
def test_warmup_flag_and_drop():
    flagged = run(long_path(), warmup_days=90)
    assert flagged.candidates["warmup"].to_list() == [True]
    dropped = run(long_path(), warmup_days=90, drop_warmup=True)
    assert dropped.candidates.height == 0 and dropped.funnel["warmup_dropped"] == 1


def test_sweep_group_split_changes_the_s1():
    swing = run(long_path(), s1_groups=("swing",), s1_swing_scales=("int",), tp_groups=("round",))
    r = swing.candidates.row(0, named=True)
    assert r["sweep_group"] == "swing" and r["s1_at"] == dt.datetime(2024, 1, 2, 8, 30, tzinfo=UTC)  # the int swing low
    assert r["s2_at"] == dt.datetime(2024, 1, 2, 9, 5, tzinfo=UTC)
    none = run(long_path(), s1_groups=("pd",))
    assert none.candidates.height == 0 and none.funnel["s1_rejected:group"] >= 4 and none.funnel["s1"] == 0


def test_swing_sweeps_need_an_allowed_scale():
    res = run(long_path(), s1_groups=None)  # swing group allowed, but only the ext scale (none exists here)
    assert res.funnel["s1_rejected:swing_scale"] >= 1 and res.candidates["sweep_group"].to_list() == ["round"]
    wide = run(long_path(), s1_groups=None, s1_swing_scales=("int", "ext"))
    assert wide.funnel["s1"] > res.funnel["s1"]
    assert run(long_path(), s1_groups=("swing",)).candidates.height == 0  # int-scale swing sweeps are filtered out


def test_penetration_and_close_back_filters():
    assert run(long_path(), s1_min_pen_atr=100.0).funnel["s1_rejected:penetration"] == 1
    closes_beyond = long_path(sweep_close=-2)
    assert run(closes_beyond).candidates.height == 1  # S1 uses the breach event, not a delayed class (d-87cd)
    res = run(closes_beyond, s1_close_back=True)
    assert res.candidates.height == 0 and res.funnel["s1_rejected:no_close_back"] == 1
    assert run(long_path(), s1_close_back=True).candidates.height == 1


# ----------------------------------------------------------------------------- slices on hand cases
def unicorn_path():
    p = seg([35.5, 34.5] * 11, 35) + seg([33, 31, 29, 27, 25, 23], 34.5) + seg([24, 25, 26, 25, 24], 23)
    p += seg([22, 20, 18, 16, 14, 12], 24) + seg([13, 14, 15, 14, 13], 12) + seg([10, 8, 5], 13)
    # sweep candle is the OB (last down close, [-4, 6]); the impulse FVG [2.5, 8.8] overlaps it on [2.5, 6]
    p += [(5, 6, -4, 0.5), (0.5, 2.5, 0.2, 2.0), (2.0, 9.3, 1.9, 9.0), (9.0, 15.0, 8.8, 14.5), (14.5, 21.5, 9.0, 21.0)]
    return p + seg([18, 15, 12, 9, 6, 3, 1], 21)


def amd_path():
    p = seg([35.5, 34.5] * 40, 35)  # 22:30 UTC -> 05:10 UTC; the Asia range (01:00-05:00 UTC) has low 34.0
    p += seg([36.5, 37.5, 36.5, 35.5, 35.5, 34.5, 35.0, 35.5], 34.5) + seg([35.5, 34.5] * 12, 35)
    p += [(34.5, 34.8, 31.0, 34.2)]  # 07:50 UTC (London): wick below the Asia low, back above it
    p += seg([39.0, 44.0], 34.2)  # displacement through the swing high 38: BOS_bull with displacement
    return p + seg([42, 39, 36, 34, 33], 44)


SLICES = ("slice_crt", "slice_silver_bullet", "slice_2022_model", "slice_unicorn", "slice_amd")


def slices(res):
    r = res.candidates.row(0, named=True)
    return {k: r[k] for k in SLICES}


def only(*names):
    return {k: k in names for k in SLICES}


def test_slice_crt_matches_an_independent_h1_aggregation(long_res, short_res):
    b = bars_of(long_path())
    h1 = b.group_by_dynamic("ts_open", every="1h", closed="left").agg(l=pl.col("mid_l").min(), h=pl.col("mid_h").max(), c=pl.col("mid_c").last())
    c1, c2 = (h1.filter(pl.col("ts_open") == dt.datetime(2024, 1, 2, hh, tzinfo=UTC)).row(0, named=True) for hh in (7, 8))
    assert c2["l"] < c1["l"] and c1["l"] < c2["c"] < c1["h"]  # the 08:00 candle swept C1's low and closed back inside
    assert slices(long_res)["slice_crt"] is True
    assert short_res.candidates["slice_crt"][0] is True  # mirror: swept C1's high, closed back inside
    # H4: the sweep's candle (06:00-10:00 UTC) is still forming at S4, so the setup cannot be called a CRT yet
    assert run(long_path(), crt_htf="H4").candidates["slice_crt"].to_list() == [False]


def test_slice_silver_bullet_needs_an_fvg_zone_in_one_ny_window():
    in_window = dt.datetime(2024, 1, 2, 10, 55, tzinfo=UTC)  # S3 15:05 and S4 15:10 UTC = 10:05/10:10 NY
    assert slices(run(long_path(), start=in_window, use_ob=False)) == only("slice_crt", "slice_silver_bullet")
    assert slices(run(long_path(), start=in_window))["slice_silver_bullet"] is False  # OB zone, no FVG
    assert slices(run(long_path(), use_ob=False))["slice_silver_bullet"] is False  # 04:10 NY is outside the windows


def test_slice_2022_model_needs_displaced_fvg_and_one_killzone():
    assert slices(run(long_path(), use_ob=False)) == only("slice_crt", "slice_2022_model")
    assert slices(run(long_path()))["slice_2022_model"] is False  # OB zone
    sb = dt.datetime(2024, 1, 2, 10, 55, tzinfo=UTC)  # sweep in NY AM, entry in London close: not one killzone
    assert slices(run(long_path(), start=sb, use_ob=False))["slice_2022_model"] is False


def test_slice_unicorn_is_the_ob_fvg_intersection():
    res = run(unicorn_path())
    r = res.candidates.row(0, named=True)
    assert r["zone_type"] == "ob+fvg" and r["zone_top"] == pytest.approx(1.1006) and r["zone_bottom"] == pytest.approx(1.10025)
    assert r["s3_event_id"].split("|")[0].startswith("ob:") and r["s3_event_id"].split("|")[1].startswith("fvg:") and slices(res)["slice_unicorn"] is True
    assert slices(run(long_path()))["slice_unicorn"] is False  # OB and FVG disjoint


def test_slice_amd_london_sweep_of_the_asia_low():
    start = dt.datetime(2024, 1, 1, 22, 30, tzinfo=UTC)
    res = run(amd_path(), start=start, s1_groups=("asia",))
    r = res.candidates.row(0, named=True)
    assert r["s1_event_id"] == "swp:M5:reg:M5:asia_low:2024-01-01" and r["killzone"] == "london"
    assert slices(res) == only("slice_amd")
    assert slices(run(long_path()))["slice_amd"] is False


# ----------------------------------------------------------------------------- causality
ALL_KZ = ("asia", "london", "ny_am", "london_close", "ny_pm")
WIDE = dict(s1_swing_scales=("int", "ext"), killzones=ALL_KZ, warmup_days=0)  # permissive: many candidates on noise


def cands(bars, htf, **kw):
    return generate_setups(bars, "M5", SetupParams(**kw), suite=suite(bars, htf))


def test_truncation_equivalence_on_the_hand_path():
    path = long_path() + seg([12, 14, 13], 10)
    full_bars = bars_of(path)
    full = cands(full_bars, 1, **FAST)
    assert full.height == 1
    for k in (30, 46, 47, 50, 51, 56, 57, 58, 61):  # before S1, mid-setup, at S4 (idx 57), after
        cut = full_bars.head(k)
        t = cut["ts_close"][-1]
        got = cands(cut, 1, **FAST)
        assert got.equals(full.filter(pl.col("known_at") <= t)), k
    assert cands(full_bars.head(57), 1, **FAST).height == 0 and cands(full_bars.head(58), 1, **FAST).height == 1


@pytest.mark.parametrize("htf", [1, -1])
def test_truncation_equivalence_on_noise_and_stage_invariants(htf):
    bars = random_bars(700, seed=4, start=dt.datetime(2024, 1, 2, 0, 5, tzinfo=UTC))
    full = cands(bars, htf, **WIDE)
    assert full.height >= 3 and set(full["direction"]) == {htf}
    assert full.filter(pl.col("direction") != htf).height == 0
    for r in full.iter_rows(named=True):
        assert r["s0_at"] <= r["s1_at"] < r["s2_at"] <= r["s3_at"] < r["s4_at"] == r["known_at"]
        assert (r["tp"] - r["entry_ref"]) * r["direction"] > 0 and (r["entry_ref"] - r["sl"]) * r["direction"] > 0 and r["rr"] > 0
    assert full["candidate_id"].n_unique() == full.height
    for k in (150, 301, 420, 555, 699):
        t = bars["ts_close"][k - 1]
        got = cands(bars.head(k), htf, **WIDE)
        assert got.equals(full.filter(pl.col("known_at") <= t)), k


def test_nothing_after_known_at_is_read():
    path = long_path()
    base = cands(bars_of(path), 1, **FAST)
    wild = bars_of(path[:58] + [(10, 80, -60, 30), (30, 90, -80, -50)] * 5)  # same history to S4, chaos after it
    assert cands(wild, 1, **FAST).equals(base)


# ----------------------------------------------------------------------------- merged multi-source sweeps (injected)
S1_AT = dt.datetime(2024, 1, 2, 8, 50, tzinfo=UTC)  # the real round-level sweep bar of long_path()


def inject_sweep(groups, scales=None, types=None, ids=None, htf=1):
    """Real `run_inputs` result with its sweep_breach events replaced by ONE merged breach at the S1 bar."""
    b = bars_of(long_path())
    r = suite(b, htf)
    ev = r.events
    scales = scales or [None] * len(groups)
    types = types or list(groups)
    ids = ids or [f"reg:M5:{t}:{k}" for k, t in enumerate(types)]
    attrs = {"level_ids": ids, "level_types": types, "groups": list(groups), "scales": list(scales), "primary_level_id": ids[0],
             "primary_level_type": types[0], "primary_group": groups[0], "primary_scale": scales[0], "n_levels": len(groups),
             "level_id": ids[0], "level_type": types[0], "group": groups[0], "side": "SSL", "penetration_atr": 1.0,
             "penetration_pips": 4.0, "close_beyond": False, "N": 3}
    row = ev.filter(pl.col("type") == "sweep_breach").filter(pl.col("known_at") == S1_AT).row(0, named=True)
    row = {**row, "event_id": "swp:M5:syn", "attrs": json.dumps(attrs), "direction": -1, "price": 1.1000}
    r.events = pl.concat([ev.filter(pl.col("type") != "sweep_breach"), pl.DataFrame([row], schema=ev.schema)])
    return b, r


def run_syn(groups, scales=None, types=None, ids=None, **kw):
    b, r = inject_sweep(groups, scales, types, ids)
    return generate_setups_ex(b, "M5", SetupParams(**{"tp_groups": ("round",), "warmup_days": 0, **kw}), suite=r)


def test_merged_swing_int_plus_eq_qualifies_through_eq():
    res = run_syn(["swing", "eq"], ["int", None], ["swing_low", "eql"], ["sw-int", "eq-1"], s1_groups=("swing", "eq"))
    r = res.candidates.row(0, named=True)
    assert r["sweep_group"] == "eq" and r["s1_event_id"] == "swp:M5:syn"
    assert res.funnel["s1"] == 1 and res.funnel["s1_rejected:swing_scale"] == 0
    assert run_syn(["swing", "eq"], ["int", None], s1_groups=("swing",)).funnel["s1_rejected:swing_scale"] == 1  # eq not allowed


def test_merged_swing_int_plus_ext_qualifies_through_ext_only():
    res = run_syn(["swing", "swing"], ["int", "ext"], ["swing_low"] * 2, ["sw-int", "sw-ext"], s1_groups=("swing",))
    assert res.candidates["sweep_group"].to_list() == ["swing"] and res.funnel["s1"] == 1
    only_int = run_syn(["swing", "swing"], ["int", "int"], ["swing_low"] * 2, s1_groups=("swing",))
    assert only_int.candidates.height == 0 and only_int.funnel["s1_rejected:swing_scale"] == 1


def test_placebo_is_never_a_sweep_group():
    allp = run_syn(["placebo", "placebo"], s1_groups=None)
    assert allp.candidates.height == 0 and allp.funnel["s1_rejected:group"] == 1
    mixed = run_syn(["placebo", "round"], s1_groups=None)
    assert mixed.candidates["sweep_group"].to_list() == ["round"]
    assert run_syn(["placebo", "round"], s1_groups=("placebo", "round")).candidates["sweep_group"].to_list() == ["round"]


def test_no_allowed_source_is_rejected_with_the_right_reason():
    wrong_group = run_syn(["pd", "round"], s1_groups=("swing",))
    assert wrong_group.candidates.height == 0 and wrong_group.funnel["s1_rejected:group"] == 1
    wrong_scale = run_syn(["swing", "pd"], ["int", None], s1_groups=("swing", "pd"), s1_swing_scales=("ext",))
    assert wrong_scale.candidates["sweep_group"].to_list() == ["pd"]  # pd source still qualifies
    only_swing = run_syn(["swing", "round"], ["int", None], s1_groups=("swing",), s1_swing_scales=("ext",))
    assert only_swing.candidates.height == 0 and only_swing.funnel["s1_rejected:swing_scale"] == 1


def test_amd_slice_fires_when_asia_low_is_a_non_primary_source():
    both = run_syn(["round", "asia"], None, ["round", "asia_low"], s1_groups=("round", "asia"))
    assert both.candidates["slice_amd"].to_list() == [True]  # London sweep bar, S2 closes back above the level
    assert run_syn(["round", "asia"], None, ["round", "asia_high"], s1_groups=("round", "asia")).candidates["slice_amd"][0] is False
    assert run_syn(["round"], None, ["round"]).candidates["slice_amd"][0] is False


# ----------------------------------------------------------------------------- replayed OB state at birth
def with_ob_state(**state):
    b = bars_of(long_path())
    r = suite(b)
    ev = r.events.with_columns(pl.when(pl.col("type") == "order_block").then(
        pl.col("state").map_elements(lambda s: json.dumps({**json.loads(s), **state}), return_dtype=pl.String)).otherwise(pl.col("state")).alias("state"))
    r.events = ev
    return b, r


def test_ob_born_invalidated_is_skipped_and_the_fvg_forms_the_setup():
    b, r = with_ob_state(invalidated_at="2024-01-02T09:05:00+00:00", ended_at="2024-01-02T09:05:00+00:00")
    # the OB event carrying the S2 break is dead at birth; the impulse FVG alone is the zone
    only_ob_dead = generate_setups_ex(b, "M5", SetupParams(**FAST), suite=r)
    assert only_ob_dead.candidates["zone_type"].to_list() == ["fvg"] and only_ob_dead.candidates["s3_event_id"][0].startswith("fvg:")
    assert generate_setups_ex(b, "M5", SetupParams(**FAST, use_fvg=False), suite=r).candidates.height == 0
    assert generate_setups_ex(b, "M5", SetupParams(**FAST, use_fvg=False), suite=r).funnel["s3_no_zone"] == 1


def test_ob_touched_before_s3_still_needs_a_fresh_touch_after_s3(long_res):
    b, r = with_ob_state(touched_at="2024-01-02T09:05:00+00:00", mitigated_close_at="2024-01-02T09:05:00+00:00")
    got = generate_setups_ex(b, "M5", SetupParams(**FAST), suite=r).candidates
    assert got.height == 1 and got["zone_type"][0] == "ob"
    assert got["s4_at"][0] > got["s3_at"][0] and got.equals(long_res.candidates)  # same S4 as the untouched case (09:45)


# ----------------------------------------------------------------------------- news gate needs a calendar
def test_block_news_without_calendar_raises():
    b = bars_of(long_path())
    r = run_inputs(b, "M5")  # no calendar -> no blackout column
    r.features = r.features.with_columns(pl.lit(1).cast(pl.Int64).alias(HTF))
    with pytest.raises(ValueError, match="news calendar"):
        generate_setups_ex(b, "M5", SetupParams(**FAST), suite=r)
    assert generate_setups_ex(b, "M5", SetupParams(**FAST, block_news=False), suite=r).candidates.height == 1


# ----------------------------------------------------------------------------- require_htf (S0 off)
def _ident(df):
    return {(r["known_at"], r["direction"], r["s1_event_id"]) for r in df.iter_rows(named=True)}


def test_require_htf_false_is_superset_and_key_compat():
    b = bars_of(long_path())
    on = _ident(run(long_path()).candidates)
    assert on
    for htf in (1, -1, 0):  # HTF state against / neutral: default drops it, S0-off keeps it
        off = _ident(run(long_path(), htf=htf, require_htf=False).candidates)
        assert on <= off
    assert run(long_path(), htf=-1).candidates.height == 0
    assert run(long_path(), htf=-1).funnel["s1_rejected:htf"] >= 1
    assert run(long_path(), htf=-1, require_htf=False).candidates.height == 1
    # default key unchanged by the new field; the flag distinguishes variants
    assert SetupParams().trial_key() == SetupParams(require_htf=True).trial_key() != SetupParams(require_htf=False).trial_key()
    assert SetupParams().as_dict()["require_htf"] is True
    del b


def test_require_htf_false_needs_no_htf_column():
    b = bars_of(long_path())
    r = run_inputs(b, "M5", NO_EVENTS)
    r.features = r.features.drop([c for c in r.features.columns if c == HTF])
    got = generate_setups_ex(b, "M5", SetupParams(**FAST, require_htf=False), suite=r)
    assert got.candidates.height == 1


def test_five_preregistered_variants_build():
    b = bars_of(long_path())
    r = suite(b)
    for kw in ({}, {"min_rr": 1.0}, {"require_htf": False}, {"min_rr": 1.0, "require_htf": False},
               {"s1_swing_scales": ("int", "ext"), "require_htf": False}):
        res = generate_setups_ex(b, "M5", SetupParams(**{**FAST, **kw}), suite=r)
        assert res.params.trial_key() and res.candidates.height >= 0
