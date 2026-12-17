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
