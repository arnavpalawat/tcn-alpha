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
