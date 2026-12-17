import math

import numpy as np
import pytest

from tcn_alpha.validation import stats


def test_sharpe_basic_and_annualization():
    r = np.array([0.01, -0.01, 0.02, 0.0])
    assert stats.sharpe(r) == pytest.approx(r.mean() / r.std(ddof=1))
    assert stats.sharpe(r, 252) == pytest.approx(stats.sharpe(r) * math.sqrt(252))
    assert math.isnan(stats.sharpe([0.1, 0.1, 0.1]))


def test_psr_matches_hand_computed_normal_case():
    # SR=0.1, T=250, normal: z = 0.1*sqrt(249)/sqrt(1+0.005) = 1.57028..., Phi(z) = 0.94174
    z = 0.1 * math.sqrt(249) / math.sqrt(1.005)
    assert z == pytest.approx(1.5740, abs=1e-3)
    p = stats.probabilistic_sharpe_ratio(sr=0.1, n=250)
    assert p == pytest.approx(0.9423, abs=1e-3)
    assert stats.probabilistic_sharpe_ratio(sr=0.1, n=250, sr_benchmark=0.1) == pytest.approx(0.5)


def test_psr_penalizes_negative_skew_and_fat_tails():
    base = stats.probabilistic_sharpe_ratio(sr=0.15, n=250)
    assert stats.probabilistic_sharpe_ratio(sr=0.15, n=250, skew=-1.0) < base
    assert stats.probabilistic_sharpe_ratio(sr=0.15, n=250, kurtosis=8.0) < base


def test_psr_from_returns_agrees_with_components():
    r = np.random.default_rng(1).normal(0.1, 1, 400)
    sk = float(np.mean((r - r.mean()) ** 3) / r.var() ** 1.5)
    ku = float(np.mean((r - r.mean()) ** 4) / r.var() ** 2)
    assert stats.probabilistic_sharpe_ratio(r, 0.02) == pytest.approx(
        stats.probabilistic_sharpe_ratio(sr=stats.sharpe(r), n=400, skew=sk, kurtosis=ku, sr_benchmark=0.02)
    )


def test_expected_max_sharpe_reference_values():
    assert stats.expected_max_sharpe(1, 1.0) == 0.0
    # N=100, V=1: order-statistics expectation of max of 100 N(0,1) is ~2.51; formula gives 2.5306
    assert stats.expected_max_sharpe(100, 1.0) == pytest.approx(2.5306, abs=1e-3)
    assert stats.expected_max_sharpe(100, 4.0) == pytest.approx(2 * 2.5306, abs=2e-3)
    nd = stats._N
    manual = (1 - stats.EULER_GAMMA) * nd.inv_cdf(0.99) + stats.EULER_GAMMA * nd.inv_cdf(1 - 1 / (100 * math.e))
    assert stats.expected_max_sharpe(100, 1.0) == pytest.approx(manual)


def test_expected_max_matches_simulation():
    rng = np.random.default_rng(0)
    sim = rng.normal(size=(4000, 50)).max(1).mean()
    assert stats.expected_max_sharpe(50, 1.0) == pytest.approx(sim, abs=0.08)


def test_dsr_falls_as_trials_rise_and_never_exceeds_psr0():
    r = np.random.default_rng(2).normal(0.08, 1, 500)
    vals = [stats.deflated_sharpe_ratio(r, n, 0.004) for n in (1, 5, 20, 100, 1000)]
    assert all(a > b for a, b in zip(vals, vals[1:]))
    assert vals[0] == pytest.approx(stats.probabilistic_sharpe_ratio(r, 0.0))


def test_dsr_noise_winner_is_not_significant_but_real_edge_is():
    rng = np.random.default_rng(3)
    trial = rng.normal(0, 1, (500, 100))
    srs = trial.mean(0) / trial.std(0, ddof=1)
    best = trial[:, srs.argmax()]
    assert stats.deflated_sharpe_ratio(best, 100, srs.var(ddof=1)) < 0.95
    edge = rng.normal(0.25, 1, 500)  # per-period SR 0.25 over 500 obs
    assert stats.deflated_sharpe_ratio(edge, 100, srs.var(ddof=1)) > 0.95


def test_pbo_validation_and_structure():
    with pytest.raises(ValueError):
        stats.pbo_cscv(np.zeros((100, 1)))
    with pytest.raises(ValueError):
        stats.pbo_cscv(np.zeros((100, 3)), n_blocks=5)
    res = stats.pbo_cscv(np.random.default_rng(0).normal(size=(120, 4)), n_blocks=6)
    assert res.n_combinations == math.comb(6, 3) == len(res.logits)


def test_pbo_hand_example_perfectly_stable_ranking():
    # strategy 2 is always best, 0 always worst, in every block: n* is always 2, OOS rank 3 of 3 -> w=.75
    t = 40
    base = np.tile(np.array([-1.0, 0.0, 1.0]), (t, 1))
    noise = np.random.default_rng(0).normal(0, 0.01, (t, 3))
    res = stats.pbo_cscv(base + noise, n_blocks=4)
    assert res.pbo == 0.0
    assert np.allclose(res.logits, math.log(0.75 / 0.25))


def test_pbo_planted_edge_near_zero_and_noise_near_half():
    rng = np.random.default_rng(4)
    noise = rng.normal(0, 1, (1200, 10))
    edge = noise.copy()
    edge[:, 0] += 0.25
    assert stats.pbo_cscv(edge, n_blocks=12).pbo < 0.1
    pbos = [stats.pbo_cscv(np.random.default_rng(10 + i).normal(size=(1200, 10)), 12).pbo for i in range(8)]
    assert 0.35 < float(np.mean(pbos)) < 0.75


def test_spa_rejects_planted_edge_and_keeps_pvalue_order():
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1, (500, 10))
    x[:, 4] += 0.3
    res = stats.spa_test(x, n_boot=300, seed=1)
    assert res.best_index == 4
    assert res.p_consistent < 0.02
    assert res.p_lower <= res.p_consistent + 1e-12 <= res.p_upper + 2e-12


def test_spa_uses_benchmark():
    rng = np.random.default_rng(6)
    x = rng.normal(0.3, 1, (500, 3))
    bench = x[:, 0].copy()  # strategy 0 identical to benchmark; others also +0.3 but noise-only vs bench
    hi = stats.spa_test(x, benchmark=bench - 0.5, n_boot=200, seed=0)
    assert hi.p_consistent < 0.01
    assert stats.spa_test(x[:, :1], benchmark=bench, n_boot=200, seed=0).p_consistent > 0.5


def test_spa_null_rejection_rate_near_nominal():
    rej = sum(
        stats.spa_test(np.random.default_rng(100 + s).normal(size=(300, 8)), n_boot=200, seed=s).p_consistent < 0.05
        for s in range(80)
    )
    assert rej / 80 <= 0.14  # nominal 0.05; binomial slack for 80 reps


def test_spa_does_not_reject_when_all_strategies_worse():
    x = np.random.default_rng(7).normal(-0.3, 1, (400, 5))
    assert stats.spa_test(x, n_boot=200, seed=0).p_consistent > 0.5


def test_spa_deterministic_given_seed():
    x = np.random.default_rng(8).normal(size=(200, 3))
    assert stats.spa_test(x, n_boot=100, seed=3) == stats.spa_test(x, n_boot=100, seed=3)
