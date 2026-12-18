"""P2.6 detector experiments: SYNTHETIC bars only (no real data is read anywhere in this file)."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl
import pytest

from tcn_alpha.research import detector_experiments as de
from tcn_alpha.validation import trials

UTC = dt.timezone.utc
T0 = dt.datetime(2024, 1, 2, 0, 5, tzinfo=UTC)
PIP = 1e-4


def bars_from_closes(closes, *, spread=0.0001, minutes=5, start=T0, wick=0.00003) -> pl.DataFrame:
    """Vectorised bars in the real schema from a mid-close path (o = previous close)."""
    c = np.asarray(closes, float)
    o = np.concatenate([[c[0]], c[:-1]])
    h, l = np.maximum(o, c) + wick, np.minimum(o, c) - wick
    ts = [start + dt.timedelta(minutes=minutes * i) for i in range(len(c))]
    dtp = pl.Datetime("us", "UTC")
    return pl.DataFrame({
        "ts_close": ts, "mid_o": o, "mid_h": h, "mid_l": l, "mid_c": c,
        "bid_c": c - spread / 2, "ask_c": c + spread / 2, "bid_l": l - spread / 2, "ask_h": h + spread / 2,
        "spread_mean": spread}).with_columns(pl.col("ts_close").cast(dtp))


def flat_noise_path(n=600, seed=1, sigma=0.0002):
    r = np.random.default_rng(seed)
    return 1.10 + np.cumsum(r.normal(0, sigma, n))


# ------------------------------------------------------------------------------------------ forward returns

def test_forward_returns_exact_values_and_sides():
    closes = [1.1000, 1.1002, 1.1006, 1.1010, 1.1008, 1.1004]
    ba = de.BarArrays.from_frame(bars_from_closes(closes, spread=0.0002))
    fr = de.forward_returns(ba, [1, 1], [1, -1], [2], de.constant_cost(0.5)).sort("direction", descending=True)
    long_, short = fr.row(0, named=True), fr.row(1, named=True)
    assert long_["gross_pips"] == pytest.approx(8.0)  # 1.1010 - 1.1002
    assert long_["exec_pips"] == pytest.approx(8.0 - 2.0)  # buy ask, sell bid: pays one full spread
    assert long_["net_pips"] == pytest.approx(7.5)
    assert short["gross_pips"] == pytest.approx(-8.0)
    assert short["exec_pips"] == pytest.approx(-8.0 - 2.0)
    assert long_["mfe_pips"] == pytest.approx((1.1010 + 0.00003 - 1.1002) / PIP, abs=1e-6)
    assert long_["hit_target"] == 1.0 and long_["bars_to_target"] == 2.0  # >=5 pips by bar i+2


def test_forward_returns_drops_past_end_and_gaps():
    closes = np.linspace(1.10, 1.11, 40)
    b = bars_from_closes(closes)
    ts = b["ts_close"].to_list()
    ts[20:] = [t + dt.timedelta(days=2) for t in ts[20:]]  # weekend-like gap between bar 19 and 20
    ba = de.BarArrays.from_frame(b.with_columns(pl.Series("ts_close", ts).cast(pl.Datetime("us", "UTC"))))
    fr = de.forward_returns(ba, [5, 19, 38], [1, 1, 1], [3], de.constant_cost(0))
    assert fr["idx"].to_list() == [5]  # 19 spans the gap, 38 runs past the end


def test_costs_make_net_smaller_than_gross():
    ba = de.BarArrays.from_frame(bars_from_closes(flat_noise_path()))
    idx = np.arange(10, 500, 7)
    fr = de.forward_returns(ba, idx, np.where(idx % 2 == 0, 1, -1), [3, 6], de.constant_cost(0.6))
    assert (fr["net_pips"] < fr["gross_pips"]).all()
    assert fr["net_pips"].mean() == pytest.approx(fr["gross_pips"].mean() - 0.6)
    assert (fr["exec_pips"] < fr["gross_pips"]).all()  # positive quoted spread


def test_session_labels():
    ts = [dt.datetime(2024, 1, 2, h, m, tzinfo=UTC) for h, m in ((8, 0), (8, 5), (13, 0), (3, 0), (1, 0))]
    df = pl.DataFrame({"ts_close": ts}).with_columns(pl.col("ts_close").cast(pl.Datetime("us", "UTC")))
    # NY = UTC-5 in January: 03:00, 03:05 (london 2-5), 08:00 (nyam 7-10), 22:00 (asia 20-24), 20:00 (asia: start is exclusive)
    assert df.select(de.session_expr().alias("s"))["s"].to_list() == ["london", "london", "nyam", "asia", "other"]


# ------------------------------------------------------------------------------------------ bootstrap

def test_bootstrap_deterministic_and_detects_difference():
    r = np.random.default_rng(3)
    a, b = r.normal(1.0, 1.0, 400), r.normal(0.0, 1.0, 400)
    ca, cb = np.arange(400) // 4, np.arange(400) // 4
    x = de.cluster_bootstrap(a, ca, b, cb, n_boot=500, seed=7)
    y = de.cluster_bootstrap(a, ca, b, cb, n_boot=500, seed=7)
    assert x == y
    assert x["ci_lo"] > 0 and x["p"] < 0.01 and x["diff"] == pytest.approx(a.mean() - b.mean())
    z = de.cluster_bootstrap(b, cb, n_boot=500, seed=7)  # vs zero
    assert z["ci_lo"] < 0 < z["ci_hi"]


def test_bootstrap_empty_is_nan_not_error():
    out = de.cluster_bootstrap(np.array([]), np.array([]), n_boot=10)
    assert math.isnan(out["diff"]) and out["n_a"] == 0


def test_trial_log_one_row_per_comparison(tmp_path):
    log = tmp_path / "t.jsonl"
    rows = [{"group": "g", "horizon": 3, "metric": "net_pips", "n_a": 5, "diff": float("nan"), "p": 0.5}]
    assert de.log_comparisons("p2_6_x", {"seed": 0}, rows, log_path=log) == 1
    rec = trials.read_trials(log_path=log)
    assert len(rec) == 1 and rec[0]["params"]["horizon"] == 3 and rec[0]["metrics"]["diff"] is None


# ------------------------------------------------------------------------------------------ round numbers

def ar_path(n, seed, push_pips=0.0, push_bars=6, sigma_pips=3.0, phi=0.999):
    """Mean-reverting walk around 1.1050 (stationary sd ~ 67 pips, so it crosses the 1.1000/1.1100 lines often).
    After every close-crossing of a 00 line the next `push_bars` bars get an extra `push_pips` in the crossing
    direction: the planted Osler effect. push_pips=0 is the null."""
    noise = np.random.default_rng(seed).normal(0, sigma_pips * PIP, n)
    w, left, sgn, prev, out = 0.0, 0, 0, 1.1050, np.empty(n)
    for t in range(n):
        w = phi * w + noise[t] + (sgn * push_pips * PIP if left else 0.0)
        left = max(left - 1, 0)
        c = 1.1050 + w
        if math.floor(c / 0.01 + 1e-9) != math.floor(prev / 0.01 + 1e-9):
            left, sgn = push_bars, (1 if c > prev else -1)
        out[t] = prev = c
    return out


def row(cmp_df, family, baseline, horizon, metric):
    r = cmp_df.filter((pl.col("family") == family) & (pl.col("baseline") == baseline) & (pl.col("horizon") == horizon)
                      & (pl.col("metric") == metric))
    assert r.height == 1
    return r.row(0, named=True)


def run_round(push, seed, **kw):
    bars = bars_from_closes(ar_path(60_000, seed, push_pips=push))
    return de.round_number_experiment(bars, de.constant_cost(0.6), horizons=(3, 6), n_boot=300, seed=1, **kw)


def test_planted_round_number_effect_real_beats_placebo(tmp_path):
    obs, cmp_df = run_round(1.5, seed=11, log_path=tmp_path / "t.jsonl")
    r = row(cmp_df, "round_00", "placebo", 6, "gross_pips")
    assert r["n_a"] > 100 and r["diff"] > 3.0 and r["ci_lo"] > 0 and r["p"] < 0.01
    assert row(cmp_df, "round_00", "placebo", 6, "net_pips")["ci_lo"] > 0  # survives the 0.6 pip cost
    # 50 lines carry no planted push: no effect there
    r50 = row(cmp_df, "round_50", "placebo", 6, "gross_pips")
    assert r50["ci_lo"] < 0 < r50["ci_hi"]
    assert set(obs["family"].unique()) == {"round_00", "round_50", "placebo"}


def test_random_walk_has_no_round_number_effect(tmp_path):
    _, cmp_df = run_round(0.0, seed=12, log_path=tmp_path / "t.jsonl")
    for fam in ("round_00", "round_50"):
        r = row(cmp_df, fam, "placebo", 6, "gross_pips")
        assert r["n_a"] > 50
        assert r["ci_lo"] < 0 < r["ci_hi"], (fam, r)


def test_round_number_net_below_gross_and_deterministic(tmp_path):
    a = run_round(1.5, seed=11, log_path=tmp_path / "a.jsonl")
    b = run_round(1.5, seed=11, log_path=tmp_path / "b.jsonl")
    assert a[0].equals(b[0]) and a[1].equals(b[1])
    g, n = (row(a[1], "round_00", "zero", 6, m) for m in ("gross_pips", "net_pips"))
    assert n["mean_a"] == pytest.approx(g["mean_a"] - 0.6) and n["mean_a"] < g["mean_a"]


def test_round_number_every_comparison_is_a_trial(tmp_path):
    log = tmp_path / "t.jsonl"
    _, cmp_df = run_round(0.0, seed=12, log_path=log)
    recs = trials.read_trials("p2_6_round_numbers", log_path=log)
    assert len(recs) == cmp_df.height > 0
    assert all(r["params"]["seed"] == 1 and "family" in r["params"] and "horizon" in r["params"] for r in recs)


def test_grid_crossings_refractory_and_placebo_exclusion():
    c = [1.0995, 1.1005, 1.0995, 1.1005, 1.1006] + [1.1010] * 20 + [1.0990]  # crossings at bars 1, 2, 3 and 25
    ba = de.BarArrays.from_frame(bars_from_closes(c))
    idx, d = de.grid_crossings(ba, 100, 0, refractory=3)  # bars 2 and 3 chop inside the refractory window of bar 1
    assert idx.tolist() == [1, 25] and d.tolist() == [1, -1]
    idx, d = de.grid_crossings(ba, 100, 0, refractory=2)  # bar 2 is 1 bar after bar 1 (skipped), bar 3 is 2 after (kept)
    assert idx.tolist() == [1, 3, 25] and d.tolist() == [1, 1, -1]
    idx, _ = de.grid_crossings(ba, 50, 0, refractory=2, exclude_near_50=2.0)  # every line of a 50-grid is a 00/50 line
    assert len(idx) == 0


# ------------------------------------------------------------------------------------------ sweep classes

def _ev(eid, ts, direction, attrs):
    from tcn_alpha.smc.core import Event
    return Event(event_id=eid, type="sweep_breach", direction=direction, tf="M5", known_at=ts, anchor_at=ts, price=1.1,
                 attrs=attrs)


def _tables(specs):
    """specs: (id, bar_idx, direction, attrs, resolved_class, resolved_bar_idx|None) -> core event/update frames."""
    from tcn_alpha.smc.core import StateUpdate, events_frame, updates_frame
    at = lambda i: T0 + dt.timedelta(minutes=5 * i)  # noqa: E731
    evs = [_ev(s[0], at(s[1]), s[2], s[3]) for s in specs]
    ups = [StateUpdate(s[0], at(s[5]), {"resolved_class": s[4], "resolved_at": at(s[5])}) for s in specs if s[4]]
    return events_frame(evs), updates_frame(ups)


def test_sweep_table_reads_primary_fields_and_buckets_depth():
    a_old = {"level_type": "pdh", "group": "pd", "penetration_atr": 0.1}
    a_new = {"primary_level_type": "round", "primary_group": "round", "level_type": "stale", "group": "stale",
             "penetration_atr": 0.7}
    a_plc = {"level_type": "placebo", "group": "placebo", "penetration_atr": 2.0}
    a_nan = {"level_type": "swing_high", "group": "swing", "penetration_atr": float("nan")}
    ev, up = _tables([("a", 10, 1, a_old, "wick_sweep", 10), ("b", 12, -1, a_new, "held_breakout", 15),
                      ("c", 14, 1, a_plc, "failed_breakout", 16), ("d", 20, 1, a_nan, None, None)])
    t = de.sweep_table(ev, up).sort("event_id")
    assert t["level_type"].to_list() == ["pdh", "round", "placebo", "swing_high"]
    assert t["group"].to_list() == ["pd", "round", "placebo", "swing"]
    assert t["depth"].to_list() == ["<0.25", "0.5-1", "1+", "na"]
    assert t["is_placebo"].to_list() == [False, False, True, False]
    assert t["resolved_class"].to_list() == ["wick_sweep", "held_breakout", "failed_breakout", "unresolved"]
    assert t["resolved_at"][1] == T0 + dt.timedelta(minutes=75)  # delayed target stamped at its own update


def test_base_rates_hand_counts():
    a = lambda g: {"level_type": g, "group": g, "penetration_atr": 0.3}  # noqa: E731
    specs = [("e%d" % i, i, 1, a("round"), c, i + 1) for i, c in enumerate(
        ["wick_sweep", "wick_sweep", "failed_breakout", "held_breakout"])]
    specs += [("p%d" % i, 10 + i, 1, a("placebo"), c, 11 + i) for i, c in enumerate(["held_breakout", None])]
    ev, up = _tables(specs)
    r = de.sweep_base_rates(de.sweep_table(ev, up), ["group"]).sort("group")
    d = {x["group"]: x for x in r.iter_rows(named=True)}
    assert (d["round"]["n"], d["round"]["n_wick_sweep"], d["round"]["n_failed_breakout"], d["round"]["n_held_breakout"]) == (4, 2, 1, 1)
    assert d["round"]["rate_wick_sweep"] == pytest.approx(0.5) and d["round"]["rate_held_breakout"] == pytest.approx(0.25)
    assert d["placebo"]["n_unresolved"] == 1 and d["placebo"]["rate_held_breakout"] == pytest.approx(1.0)


def test_detector_series_class_counts():
    """Hand-built path through the real SweepDetector, restricted to round levels. Expected: wick x2 (BSL 1.1000, SSL 1.0950),
    failed x1 (1.1050), held x1 (1.1100)."""
    from tcn_alpha.smc.core import run_detector
    from tcn_alpha.smc.sweep import SweepDetector
    p = PIP
    closes = [1.0990] * 21 + [1.0995, 1.0995]
    wick_bar = 21  # its HIGH goes through 1.1000 (set below) but it closes back inside
    for x in np.arange(1.0995 + 5 * p, 1.1046, 5 * p):  # climb, crossing the already-swept 1.1000
        closes.append(round(float(x), 5))
    closes += [1.1053, 1.1046]  # failed breakout of 1.1050: close beyond, then back inside next bar
    for x in np.arange(1.1046 + 5 * p, 1.1099, 5 * p):
        closes.append(round(float(x), 5))
    closes += [1.1103, 1.1104, 1.1104, 1.1105]  # held: beyond 1.1100 for N=3 more closes
    for x in np.arange(1.1105 - 10 * p, 1.0954, -10 * p):  # descend through swept levels
        closes.append(round(float(x), 5))
    closes += [1.0953]
    sslbar = len(closes) - 1
    b = bars_from_closes(closes)
    hi, lo = b["mid_h"].to_numpy().copy(), b["mid_l"].to_numpy().copy()
    hi[wick_bar] = 1.1003
    lo[sslbar] = 1.0946
    b = b.with_columns(mid_h=pl.Series(hi), mid_l=pl.Series(lo), ask_h=pl.Series(hi + 0.00005), bid_l=pl.Series(lo - 0.00005))
    res = run_detector(SweepDetector("M5", N=3, groups={"round"}), b)
    t = de.sweep_table(res.events, res.state_updates)
    counts = t.group_by("resolved_class").len().sort("resolved_class")
    got = dict(zip(counts["resolved_class"], counts["len"]))
    assert got == {"wick_sweep": 2, "failed_breakout": 1, "held_breakout": 1}, got


def planted_reversal_case(n_real=150, n_plc=150, rev_pips=1.0, seed=5, bars_n=6000):
    """Noise bars; after each REAL wick-sweep resolution bar the path reverses `rev_pips`/bar for 6 bars against the breach
    direction. Placebo sweeps get no reversal. Returns bars, events, updates."""
    r = np.random.default_rng(seed)
    step = r.normal(0, 2 * PIP, bars_n)
    pos = np.sort(r.choice(np.arange(50, bars_n - 50, 12), n_real + n_plc, replace=False))
    kind = r.permutation(["real"] * n_real + ["placebo"] * n_plc)
    dirs = r.choice([-1, 1], len(pos))
    for p_, k, d in zip(pos, kind, dirs):
        if k == "real":
            step[p_ + 1:p_ + 7] += -d * rev_pips * PIP
    bars = bars_from_closes(1.10 + np.cumsum(step))
    specs = [(f"s{i}", int(p_), int(d), {"level_type": "pdh" if k == "real" else "placebo",
                                          "group": "pd" if k == "real" else "placebo", "penetration_atr": 0.3},
              "wick_sweep", int(p_)) for i, (p_, k, d) in enumerate(zip(pos, kind, dirs))]
    return (bars, *_tables(specs))


def test_sweep_forward_return_planted_reversal_beats_placebo(tmp_path):
    bars, ev, up = planted_reversal_case()
    log = tmp_path / "t.jsonl"
    rates, obs, cmp_df = de.sweep_experiment(bars, ev, up, de.constant_cost(0.6), horizons=(6,), n_boot=300, seed=2, log_path=log)
    r = cmp_df.filter((pl.col("class") == "wick_sweep") & (pl.col("group") == "real_all") & (pl.col("baseline") == "placebo")
                      & (pl.col("metric") == "gross_pips"))
    assert r.height == 1 and r["diff"][0] > 3.0 and r["ci_lo"][0] > 0
    z = cmp_df.filter((pl.col("class") == "wick_sweep") & (pl.col("group") == "pd") & (pl.col("baseline") == "zero"))
    g, n = (z.filter(pl.col("metric") == m)["mean_a"][0] for m in ("gross_pips", "net_pips"))
    assert n == pytest.approx(g - 0.6) and n < g
    assert obs["event_id"].n_unique() == 300
    assert len(trials.read_trials("p2_6_sweep_outcomes", log_path=log)) == cmp_df.height
    assert rates.filter(pl.col("dim") == "group")["n"].sum() == 300


def test_sweep_no_reversal_means_no_difference():
    bars, ev, up = planted_reversal_case(rev_pips=0.0, seed=6)
    _, _, cmp_df = de.sweep_experiment(bars, ev, up, de.constant_cost(0.6), horizons=(6,), n_boot=300, seed=2, log=False)
    r = cmp_df.filter((pl.col("group") == "real_all") & (pl.col("baseline") == "placebo") & (pl.col("metric") == "gross_pips"))
    assert r["ci_lo"][0] < 0 < r["ci_hi"][0]


def test_sweep_unresolved_and_empty_are_handled():
    bars = bars_from_closes(flat_noise_path(200))
    ev, up = _tables([("u", 100, 1, {"level_type": "pdh", "group": "pd", "penetration_atr": 0.3}, None, None)])
    rates, obs, cmp_df = de.sweep_experiment(bars, ev, up, de.constant_cost(0.6), horizons=(3,), n_boot=50, log=False)
    assert obs.height == 0 and cmp_df.height == 0 and rates.filter(pl.col("dim") == "group")["n_unresolved"][0] == 1
    ev0, up0 = _tables([])
    assert de.sweep_experiment(bars, ev0, up0, de.constant_cost(0.6), log=False)[0].height == 0


# ------------------------------------------------------------------------------------------ displacement

def disp_path(n=40_000, seed=21, cont_pips=0.0, big_p=0.04):
    """2-pip noise; with probability big_p a 14-pip body bar (a displacement) followed by `cont_pips`/bar for 4 bars."""
    r = np.random.default_rng(seed)
    step = r.normal(0, 2 * PIP, n)
    big = r.random(n) < big_p
    big[:50] = False
    sign = r.choice([-1, 1], n)
    step[big] = sign[big] * 14 * PIP
    for i in np.flatnonzero(big):
        if i + 5 < n:
            step[i + 1:i + 5] += sign[i] * cont_pips * PIP
    return 1.10 + np.cumsum(step)


def disp_events(closes):
    from tcn_alpha.smc.core import run_detector
    from tcn_alpha.smc.displacement import Displacement
    b = bars_from_closes(closes, wick=0.00001)
    return b, run_detector(Displacement("M5", m=3.0), b).events  # m=3: noise bars (2-pip sigma) never qualify


def test_match_controls_share_stratum_and_exclude_displacements():
    b, ev = disp_events(disp_path(8000))
    ba = de.BarArrays.from_frame(b)
    pos = pl.DataFrame({"known_at": b["ts_close"], "idx": np.arange(b.height)})
    e = ev.join(pos, on="known_at")
    d_idx, d_dir = e["idx"].to_numpy(), e["direction"].to_numpy().astype(np.int64)
    c_idx, owner = de.match_controls(ba, d_idx, d_dir, n_controls=3, n_atr_buckets=3, seed=4)
    assert len(c_idx) == 3 * len(np.unique(owner)) > 100
    assert not np.isin(c_idx, d_idx).any()  # never a displacement bar
    edges = np.quantile(ba.atr_prev[np.isfinite(ba.atr_prev)], [1 / 3, 2 / 3])
    bk = lambda i: np.searchsorted(edges, ba.atr_prev[i], side="right")  # noqa: E731
    o = d_idx[owner]
    assert (ba.session[c_idx] == ba.session[o]).all()
    assert (bk(c_idx) == bk(o)).all()
    assert (np.sign(ba.mid_c[c_idx] - ba.mid_o[c_idx]) == d_dir[owner]).all()
    again = de.match_controls(ba, d_idx, d_dir, n_controls=3, n_atr_buckets=3, seed=4)
    assert (again[0] == c_idx).all() and (again[1] == owner).all()  # deterministic


def test_displacement_planted_continuation_vs_null(tmp_path):
    b, ev = disp_events(disp_path(cont_pips=1.0))
    log = tmp_path / "t.jsonl"
    obs, cmp_df, summ = de.displacement_experiment(b, ev, de.constant_cost(0.6), horizons=(4,), n_boot=300, seed=3, log_path=log)
    r = cmp_df.filter((pl.col("session") == "all") & (pl.col("baseline") == "matched_control") & (pl.col("metric") == "gross_pips"))
    assert r["diff"][0] > 2.5 and r["ci_lo"][0] > 0 and summ["n_unmatched"] < 0.1 * summ["n_displacement"]
    g, n = (cmp_df.filter((pl.col("session") == "all") & (pl.col("baseline") == "zero") & (pl.col("metric") == m))["mean_a"][0]
            for m in ("gross_pips", "net_pips"))
    assert n == pytest.approx(g - 0.6) and n < g
    assert len(trials.read_trials("p2_6_displacement", log_path=log)) == cmp_df.height
    assert set(obs["kind"].unique()) == {"displacement", "control"}

    b0, ev0 = disp_events(disp_path(cont_pips=0.0, seed=22))
    _, c0, _ = de.displacement_experiment(b0, ev0, de.constant_cost(0.6), horizons=(4,), n_boot=300, seed=3, log=False)
    r0 = c0.filter((pl.col("session") == "all") & (pl.col("baseline") == "matched_control") & (pl.col("metric") == "gross_pips"))
    assert r0["ci_lo"][0] < 0 < r0["ci_hi"][0]


def test_displacement_deterministic():
    b, ev = disp_events(disp_path(10_000, cont_pips=1.0))
    a = de.displacement_experiment(b, ev, de.constant_cost(0.6), horizons=(4,), n_boot=100, seed=3, log=False)
    c = de.displacement_experiment(b, ev, de.constant_cost(0.6), horizons=(4,), n_boot=100, seed=3, log=False)
    assert a[0].equals(c[0]) and a[1].equals(c[1]) and a[2] == c[2]


# ------------------------------------------------------------------------------------------ runner, report, entry point

def test_run_all_logs_every_comparison_and_writes_reports(tmp_path):
    from tcn_alpha.smc.core import run_detector
    from tcn_alpha.smc.displacement import Displacement
    from tcn_alpha.smc.sweep import SweepDetector
    b = bars_from_closes(disp_path(12_000, cont_pips=1.0, seed=31), wick=0.00005)
    disp = run_detector(Displacement("M5", m=3.0), b)
    ev, up = de.run_detectors(b, "M5")
    log = tmp_path / "trials.jsonl"
    res = de.run_all(b, ev, up, de.constant_cost(0.6), horizons=(3, 6), n_boot=50, seed=1, log_path=log)
    n_cmp = sum(res[k].height for k in ("round_numbers", "sweep_outcomes", "displacement"))
    assert n_cmp > 0 and len(trials.read_trials(log_path=log)) == n_cmp
    assert {r["experiment"] for r in trials.read_trials(log_path=log)} <= {
        "p2_6_round_numbers", "p2_6_sweep_outcomes", "p2_6_displacement"}
    files = de.write_reports(res, tmp_path / "out")
    assert all(f.exists() for f in files)
    assert "| family |" in (tmp_path / "out" / "round_numbers.md").read_text()


def test_markdown_blanks_nan_and_handles_empty():
    df = pl.DataFrame({"a": [1.23456, float("nan"), None], "b": ["x", "y", "z"]})
    md = de.to_markdown(df)
    assert "| 1.235 | x |" in md and "|  | y |" in md and "|  | z |" in md
    assert de.to_markdown(pl.DataFrame()) == "(empty)"


def test_main_refuses_without_gate_confirmation(capsys):
    with pytest.raises(SystemExit):
        de.main(["--tf", "M5", "--start", "2018-01-01", "--end", "2018-02-01"])  # argparse stops before any import or read


def test_real_detector_stack_yields_placebo_sweeps_and_default_would_not():
    from tcn_alpha.smc.core import run_detector
    from tcn_alpha.smc.sweep import SweepDetector
    b = bars_from_closes(ar_path(8000, seed=41), wick=0.00005)
    ev, up = de.run_detectors(b, "M5")
    t = de.sweep_table(ev, up)
    assert t["is_placebo"].sum() > 5 and (~t["is_placebo"]).sum() > 0
    dflt = run_detector(SweepDetector("M5"), b)  # contract default excludes placebo
    assert not de.sweep_table(dflt.events, dflt.state_updates)["is_placebo"].any()
    with pytest.raises(ValueError, match="zero placebo"):
        de.sweep_experiment(b, dflt.events, dflt.state_updates, de.constant_cost(0.6), horizons=(3,), n_boot=20, log=False)


def test_merged_breach_is_placebo_only_if_all_sources_are():
    mk = lambda g, **k: {"primary_level_type": g[0], "primary_group": g[0], "groups": g, "penetration_atr": 0.3, **k}  # noqa: E731
    ev, up = _tables([("m1", 1, 1, mk(("placebo", "pd")), "wick_sweep", 1), ("m2", 2, 1, mk(["placebo", "placebo"]), "wick_sweep", 2),
                      ("m3", 3, 1, mk(("round", "placebo")), "wick_sweep", 3)])
    t = de.sweep_table(ev, up).sort("event_id")
    assert t["is_placebo"].to_list() == [False, True, False]
    assert t["group"].to_list() == ["pd", "placebo", "round"]


# ------------------------------------------------------------------------------------------ Gate 2 amendment (S1-S3)

def test_bh_qvalues_known_values_and_nan():
    q = de.bh_qvalues([0.01, 0.04, 0.03, float("nan"), 0.5])
    assert q[0] == pytest.approx(0.04) and q[1] == pytest.approx(0.0533333, abs=1e-6)
    assert q[2] == pytest.approx(0.0533333, abs=1e-6) and math.isnan(q[3]) and q[4] == pytest.approx(0.5)


def test_logging_requires_explicit_path_and_scratch_is_not_default(tmp_path):
    with pytest.raises(ValueError, match="explicit log_path"):
        de.log_comparisons("x", {}, [{"p": 0.1}], log_path=None)
    assert "scratch" in de.scratch_log_path(tmp_path).parts and de.scratch_log_path(tmp_path) != trials.default_log_path()


def test_round_comparison_has_q_and_era_columns(tmp_path):
    _, cmp_df = run_round(0.0, seed=12, log_path=tmp_path / "t.jsonl")
    assert {"q", "diff_pre", "diff_post", "same_sign"} <= set(cmp_df.columns)
    r = row(cmp_df, "round_00", "placebo", 6, "gross_pips")
    assert 0 <= r["q"] <= 1 and r["q"] >= r["p"] - 1e-12
    assert r["same_sign"] is None  # 2024-only synthetic data: the pre-2013 era is empty


def test_era_split_flags_opposite_signs():
    n = 40
    t = pl.DataFrame({"horizon": [1] * n, "day": list(range(n)), "post2013": [False] * 20 + [True] * 20,
                      "gross_pips": [1.0] * 20 + [-1.0] * 20})
    r = de.compare(t, None, keys={"k": 1}, metrics=("gross_pips",), n_boot=50)[0]
    assert r["diff_pre"] == 1.0 and r["diff_post"] == -1.0 and r["same_sign"] is False


def test_round_placebo_grid_has_same_spacing_as_real():
    assert de.PLACEBO_SPACING == de.ROUND_FAMILIES["round_00"][0] and len(de.PLACEBO_OFFSETS) == len(de.ROUND_FAMILIES)
    ba = de.BarArrays.from_frame(bars_from_closes(ar_path(60_000, 3)))
    nr = sum(len(de.grid_crossings(ba, *v, refractory=6)[0]) for v in de.ROUND_FAMILIES.values())
    npl = sum(len(de.grid_crossings(ba, de.PLACEBO_SPACING, o, refractory=6, exclude_near_50=2.0)[0]) for o in de.PLACEBO_OFFSETS)
    assert 0.5 < npl / nr < 2.0  # equal line density: comparable visit counts (old 17-pip grid had ~6x)


def test_stratified_placebo_removes_composition_confound():
    # real: all sweeps in strata A (mean 0) and B (mean 10) 50/50; placebo is 90% A, 10% B with the SAME stratum means
    def frame(n_a, n_b):
        return pl.DataFrame({"horizon": [1] * (n_a + n_b), "day": list(range(n_a + n_b)),
                             "sweep_session": ["london"] * (n_a + n_b), "post2013": [True] * (n_a + n_b),
                             "depth": ["<0.25"] * n_a + ["1+"] * n_b, "gross_pips": [0.0] * n_a + [10.0] * n_b})
    real, plc = frame(50, 50), frame(90, 10)
    naive = de.compare(real, plc, keys={}, metrics=("gross_pips",), n_boot=50)[0]["diff"]
    sr, sp = de.stratify_placebo(real, plc)
    strat = de.compare(sr, sp, keys={}, metrics=("gross_pips",), n_boot=50)[0]["diff"]
    assert naive == pytest.approx(4.0) and strat == pytest.approx(0.0)
    # strata with too few placebo rows are dropped from BOTH sides
    sr2, sp2 = de.stratify_placebo(real, frame(90, 3))
    assert set(sr2["depth"]) == {"<0.25"} and set(sp2["depth"]) == {"<0.25"}


def test_sweep_comparison_is_stratified_and_logged(tmp_path):
    bars, ev, up = planted_reversal_case()
    _, _, cmp_df = de.sweep_experiment(bars, ev, up, de.constant_cost(0.6), horizons=(6,), n_boot=100, seed=2,
                                       log_path=tmp_path / "t.jsonl")
    plc = cmp_df.filter(pl.col("baseline") == "placebo")
    assert plc.height and set(plc["stratified"].drop_nulls()) == {"session x depth"} and "q" in cmp_df.columns
