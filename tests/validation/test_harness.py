"""P3.4 / gate G3: the validation harness finds a planted edge, rejects noise, and purging matters.

All state lives in tmp dirs: TCN_ALPHA_DATA/TCN_ALPHA_ROOT are redirected for every test (autouse),
trial logs are explicit tmp paths, and nothing here calls splits.unseal or purpose="holdout".
"""

import numpy as np
import pytest

from tcn_alpha import config
from tcn_alpha.validation import stats, synthetic, trials

EDGE = 0.2
NOISE_SEEDS = range(10)
EDGE_SEEDS = range(8)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("TCN_ALPHA_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("TCN_ALPHA_ROOT", str(tmp_path / "root"))


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("harness")
    mk = lambda edge, seeds: [  # noqa: E731
        synthetic.run_experiment(synthetic.make_dataset(s, edge), log_path=d / f"{edge}-{s}.jsonl") for s in seeds
    ]
    return {"noise": mk(0.0, NOISE_SEEDS), "edge": mk(EDGE, EDGE_SEEDS), "dir": d}


def rate(rs, pred):
    return float(np.mean([pred(r) for r in rs]))


def test_dataset_is_deterministic_overlapping_and_in_dev_years():
    a, b = synthetic.make_dataset(3, 0.1), synthetic.make_dataset(3, 0.1)
    assert a.events.equals(b.events) and np.array_equal(a.x, b.x)
    assert not a.events.equals(synthetic.make_dataset(4, 0.1).events)
    t0, t1 = a.events["t0"].to_list(), a.events["t1"].to_list()
    assert all(x < y for x, y in zip(t0, t1)) and t0 == sorted(t0)
    assert sum(t1[i] > t0[i + 1] for i in range(len(t0) - 1)) > 0.9 * len(t0)  # neighbours overlap
    assert t0[0].year >= 2014 and t1[-1].year <= 2015  # development years only (sealed starts 2024)


def test_planted_edge_is_detected(runs):
    assert rate(runs["edge"], lambda r: r.best % 12 == 0) >= 0.9  # selected variant uses the signal feature
    assert rate(runs["edge"], lambda r: r.dsr > 0.95) >= 0.6  # DSR with honest N=24 still significant
    assert rate(runs["edge"], lambda r: r.spa_p < 0.05) >= 0.6  # SPA rejects vs random-entry baseline


def test_no_edge_is_rejected_near_nominal(runs):
    noise = runs["noise"]
    assert rate(noise, lambda r: r.dsr > 0.95) <= 0.2  # nominal 5%, 10 seeds -> loose
    assert rate(noise, lambda r: r.spa_p < 0.05) <= 0.3
    # ignoring selection (PSR of the best of 24) is badly liberal; DSR is what fixes that
    assert rate(noise, lambda r: r.psr_naive > 0.95) > rate(noise, lambda r: r.dsr > 0.95)


def test_pbo_high_on_noise_low_with_edge(runs):
    pbo_noise = np.mean([r.pbo for r in runs["noise"]])
    pbo_edge = np.mean([r.pbo for r in runs["edge"]])
    assert 0.3 < pbo_noise < 0.7  # theory ~0.5 for exchangeable variants
    assert pbo_edge < 0.15 and pbo_edge < pbo_noise - 0.25


def test_every_variant_is_logged_and_n_is_honest(runs):
    r = runs["noise"][0]
    log = runs["dir"] / "0.0-0.jsonl"
    assert r.n_trials == 24 == trials.count_trials(r.experiment, log_path=log)
    rec = trials.read_trials(r.experiment, log_path=log)[0]
    assert rec["params"]["model"] == "ols_sign" and len(rec["returns"]) > 100


def test_dsr_falls_as_trial_count_grows(runs):
    r = runs["edge"][0]
    rets = np.array(trials.read_trials(r.experiment, log_path=runs["dir"] / f"{EDGE}-0.jsonl")[r.best]["returns"])
    var = float(np.var(r.sharpes, ddof=1))
    d = [stats.deflated_sharpe_ratio(rets, n, var) for n in (1, 10, 100, 1000, 10000)]
    assert all(a > b for a, b in zip(d, d[1:])) and d[0] > 0.99 and d[-1] < d[0] - 0.05


def test_leakage_trap_needs_broken_purge():
    on = [synthetic.leak_trap_tstat(synthetic.make_dataset(s), purge=True) for s in range(5)]
    off = [synthetic.leak_trap_tstat(synthetic.make_dataset(s), purge=False) for s in range(5)]
    assert abs(np.mean(on)) < 1.5 and max(on) < 3.0  # purged: no edge
    assert min(off) > 2.5 and np.mean(off) > 3.0  # purge deliberately off: spurious edge


def test_leaky_folds_really_overlap_test_and_purged_folds_do_not():
    ds = synthetic.make_dataset(0)
    t1 = ds.events["t1"].to_list()
    leaky = synthetic.make_folds(ds, purge=False)
    clean = synthetic.make_folds(ds, purge=True)
    assert any(t1[i] >= f.test_start for f in leaky for i in f.train)
    assert all(t1[i] < f.test_start for f in clean for i in f.train)


def test_runner_never_touches_real_state(tmp_path):
    ds = synthetic.make_dataset(0)
    with pytest.raises(ValueError):
        synthetic.run_experiment(ds, log_path=None)
    with pytest.raises(ValueError):
        synthetic.run_experiment(ds, log_path=trials.default_log_path())
    synthetic.run_experiment(ds, log_path=tmp_path / "t.jsonl")
    # everything resolved under the redirected data dir; no ledger or default log was created
    assert config.data_dir().name == "data" and "pytest" in str(config.data_dir())
    assert not config.data_dir().exists()
