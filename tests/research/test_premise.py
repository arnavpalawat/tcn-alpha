"""P2.7 premise-test harness. SYNTHETIC DATA ONLY: nothing here loads real bars, reads data/ or calls the guarded loaders.

Synthetic market: hourly bars from 2014 (development years), AR(1) concept columns of which `c0` truly drives the
label in the planted case, context columns, and candidates every few bars with overlapping (t0, t1) labels."""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from tcn_alpha.research import premise as pm
from tcn_alpha.smc.testing import random_bars

UTC = dt.timezone.utc
START = dt.datetime(2014, 1, 6, 0, 0, tzinfo=UTC)
TSU = pl.Datetime("us", "UTC")


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("TCN_ALPHA_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("TCN_ALPHA_ROOT", str(tmp_path / "root"))


def _ar1(rng, n, rho=0.9):
    e = rng.standard_normal(n) * np.sqrt(1 - rho**2)
    x = np.empty(n)
    x[0] = rng.standard_normal()
    for i in range(1, n):
        x[i] = rho * x[i - 1] + e[i]
    return x


def make_market(seed=0, *, days=420, bpd=24, stride=5, horizon=12, k=5, beta=0.0):
    """-> (bars, features, candidates). Label depends on concept c0 at known_at with strength `beta` (0 = no signal)."""
    rng = np.random.default_rng(seed)
    n = days * bpd
    bars = random_bars(n, seed=seed, start=START + dt.timedelta(hours=1), minutes=60)
    ts = bars["ts_close"]
    cols = {f"c{j}": _ar1(rng, n) for j in range(k)}
    feats = pl.DataFrame({"ts_close": ts, **cols, "sess_kz_asia": rng.integers(0, 2, n).astype(float),
                          "reg_placebo_bsl_dist_atr": rng.standard_normal(n), "swing_int_last_high": 1.1 + rng.standard_normal(n) * 1e-3})
    b = np.arange(30, n - horizon - 2, stride)
    d = rng.choice([-1, 1], b.size)
    x0 = cols["c0"][b]
    p = 1 / (1 + np.exp(-(beta * x0 * d)))
    win = rng.random(b.size) < p
    t = ts.to_numpy()
    cand = pl.DataFrame({
        "candidate_id": [f"k{i}" for i in range(b.size)], "known_at": ts.gather(b), "tf": "H1", "direction": d.astype(np.int8),
        "label": np.where(win, 1, -1), "ret_R": np.where(win, 2.0, -1.0) + 0.05 * rng.standard_normal(b.size),
        "t0": ts.gather(b + 1), "t1": ts.gather(b + 1 + horizon), "censored": False,
    })
    return bars, feats, cand


def test_default_concept_cols_drop_context_placebo_and_price_levels():
    _, f, _ = make_market(k=3)
    assert pm.default_concept_cols(f) == ["c0", "c1", "c2"]


def test_asof_join_uses_last_bar_at_or_before_known_at_and_never_later():
    ts = np.array([10, 20, 30], dtype=np.int64)
    ka = pl.Series([5, 10, 15, 29, 30, 99], dtype=pl.Int64).cast(TSU)
    assert pm.asof_index(ka, ts).tolist() == [-1, 0, 0, 1, 2, 2]
    mat = np.array([[1.0], [2.0], [3.0]])
    g = pm.gather(mat, pm.asof_index(ka, ts))
    assert np.isnan(g[0, 0]) and g[:, 0][1:].tolist() == [1, 1, 2, 3, 3]


def test_no_lookahead_rewriting_future_rows_cannot_change_features():
    bars, f, cand = make_market(seed=2, k=3)
    cols = ["c0", "c1", "c2"]
    ts, mat = pm.feature_matrix(f, cols)
    base = pm.gather(mat, pm.asof_index(cand["known_at"], ts))
    cut = cand["known_at"][100]
    ctx0 = pm.context_matrix(bars, cand["known_at"])
    # corrupt every feature/bar row strictly after `cut`
    f2 = f.with_columns([pl.when(pl.col("ts_close") > cut).then(1e9).otherwise(pl.col(c)).alias(c) for c in cols])
    b2 = bars.with_columns([pl.when(pl.col("ts_close") > cut).then(9.0).otherwise(pl.col(c)).alias(c) for c in ("mid_h", "mid_l", "mid_c", "spread_c")])
    ts2, mat2 = pm.feature_matrix(f2, cols)
    got = pm.gather(mat2, pm.asof_index(cand["known_at"], ts2))
    ctx = pm.context_matrix(b2, cand["known_at"])
    sel = (cand["known_at"] <= cut).to_numpy()
    assert np.array_equal(base[sel], got[sel], equal_nan=True)
    assert np.array_equal(ctx0[sel], ctx[sel], equal_nan=True)
    assert not np.array_equal(base[~sel], got[~sel], equal_nan=True)  # the corruption was real


def test_context_matrix_columns_and_ranges():
    bars, _, cand = make_market(seed=1)
    ctx = pm.context_matrix(bars, cand["known_at"])
    assert ctx.shape == (cand.height, len(pm.CONTEXT_COLS))
    ok = ~np.isnan(ctx[:, 3])
    assert ok.sum() > cand.height * 0.9 and ((ctx[ok, 3] >= 0) & (ctx[ok, 3] <= 1)).all()
    assert ((ctx[:, :3].sum(axis=1) <= 1)).all() and (ctx[ok, 4] > 0).all()


@pytest.mark.parametrize("method", ["circular_shift", "block_shuffle"])
def test_placebo_preserves_marginals_and_autocorrelation_but_breaks_alignment(method):
    _, f, _ = make_market(seed=4, k=3)
    _, mat = pm.feature_matrix(f, ["c0", "c1", "c2"])
    rng = np.random.default_rng(0)
    pl_ = pm.placebo_table(mat, rng, method=method, period=24)
    assert pl_.shape == mat.shape
    for j in range(3):
        if method == "block_shuffle":  # tail rows (n % block) stay in place, so marginals are exact over the permuted blocks
            m = (mat.shape[0] // 120) * 120
            assert np.array_equal(np.sort(pl_[:m, j]), np.sort(mat[:m, j]))
        else:
            assert np.array_equal(np.sort(pl_[:, j]), np.sort(mat[:, j]))
        ac = lambda x: np.corrcoef(x[:-1], x[1:])[0, 1]  # noqa: E731
        assert abs(ac(pl_[:, j]) - ac(mat[:, j])) < 0.03  # autocorrelation kept
        assert abs(np.corrcoef(pl_[:, j], mat[:, j])[0, 1]) < 0.5  # alignment with the original broken
    # cross-column structure is preserved because all columns move together
    assert np.corrcoef(pl_[:, 0], pl_[:, 1])[0, 1] == pytest.approx(np.corrcoef(mat[:, 0], mat[:, 1])[0, 1], abs=0.03)


def test_placebo_is_deterministic_for_a_seed_and_differs_across_seeds():
    _, f, _ = make_market(seed=4, k=2)
    _, mat = pm.feature_matrix(f, ["c0", "c1"])
    a, b, c = (pm.placebo_table(mat, np.random.default_rng(s), period=24) for s in (1, 1, 2))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert pm.bars_per_day(f) == 24


# ----------------------------------------------------------------------------- heads


def test_auc_known_values_and_ties():
    assert pm.auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4])) == 1.0
    assert pm.auc(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert pm.auc(np.array([1, 0, 1, 0]), np.array([0.2, 0.3, 0.4, 0.1])) == pytest.approx(0.75)
    assert np.isnan(pm.auc(np.ones(3), np.arange(3.0)))


def test_log_loss_matches_closed_form():
    assert pm.log_loss(np.array([1, 0]), np.array([0.8, 0.3])) == pytest.approx(-(np.log(0.8) + np.log(0.7)) / 2)


def test_logistic_recovers_planted_coefficients_and_weights_matter():
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((20000, 3))
    p = pm._sigmoid(0.3 + Z @ np.array([1.5, 0.0, -1.0]))
    y = (rng.random(20000) < p).astype(float)
    b = pm.fit_logistic(Z, y, l2=1e-3)
    assert b == pytest.approx([0.3, 1.5, 0.0, -1.0], abs=0.08)
    w = np.where(Z[:, 0] > 0, 1.0, 1e-6)  # nearly ignore half of the data: still fits, differently shrunk
    assert pm.fit_logistic(Z, y, w, l2=1e-3)[1] == pytest.approx(1.5, abs=0.2)
    assert 0 < pm.fit_logistic(Z, y, l2=1e5)[1] < 0.5 * b[1]  # heavy penalty shrinks


def test_ridge_and_calibration_recover_linear_relation():
    rng = np.random.default_rng(1)
    p = rng.random(5000)
    r = -0.4 + 1.2 * p + 0.1 * rng.standard_normal(5000)
    a, b = pm.calibrate_expected_r(p, r)
    assert (a, b) == pytest.approx((-0.4, 1.2), abs=0.02)
    Z = rng.standard_normal((5000, 2))
    beta = pm.fit_ridge(Z, 1.0 + Z[:, 0] * 2, l2=1e-3)
    assert beta == pytest.approx([1.0, 2.0, 0.0], abs=0.01)


def test_standardizer_handles_nan_and_constant_columns():
    X = np.array([[1.0, 5.0, np.nan], [3.0, 5.0, 2.0], [5.0, 5.0, 4.0]])
    Z = pm.Standardizer(X)(X)
    assert np.isfinite(Z).all() and Z[:, 1].tolist() == [0, 0, 0] and Z[0, 2] == 0 and Z[:, 0].mean() == pytest.approx(0)
