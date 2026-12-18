"""Rule-1 hardening of the P2.7 premise test (Gate 2 pre-flight): deflation, era split, event-matched placebo null,
prior-based ridge strength, cluster bootstrap. SYNTHETIC DATA ONLY."""

import datetime as dt
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_premise as T  # noqa: E402  (shared synthetic market; importlib mode does not put tests/ on the path)

from tcn_alpha.research import premise as pm  # noqa: E402
from tcn_alpha.validation import trials  # noqa: E402

UTC = dt.timezone.utc
CFG = pm.PremiseConfig(n_placebo=10, n_boot=500, min_train=100, heads=("logit", "ridge"))


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("TCN_ALPHA_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("TCN_ALPHA_ROOT", str(tmp_path / "root"))


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    bars, f, c = T.make_market(seed=0, beta=0.5)
    log = tmp_path_factory.mktemp("rule1") / "t.jsonl"
    return pm.run_premise_test(c, f, bars, config=CFG, log_path=log), (bars, f, c)


def test_rule1_result_is_explicit_per_head_and_passes_on_planted_signal(planted):
    r1 = planted[0]["rule1"]
    assert [h["head"] for h in r1["heads"]] == ["logit", "ridge"]
    assert r1["rule1_pass"] is True and all(h["beats_placebo"] and h["dsr"] >= 0.95 for h in r1["heads"])
    assert r1["n_trials"] == r1["n_trials_run"] == 2 * (2 + CFG.n_placebo)  # per head: concepts, context + each placebo draw (no hard cols here)
    v = pm.premise_verdict(planted[0])
    assert v["rule1_pass"] and v["status"] == "supported" and v["rule1"]["adds_over_context_all"]


def test_no_signal_fails_rule1_on_every_seed(tmp_path):
    for seed in range(3):
        bars, f, c = T.make_market(seed=seed, beta=0.0)
        res = pm.run_premise_test(c, f, bars, config=CFG, log_path=tmp_path / f"t{seed}.jsonl")
        r1 = res["rule1"]
        assert r1["rule1_pass"] is False and pm.premise_verdict(res)["status"] == "not_supported"
        assert r1["rule1_pass"] == all(h["beats_placebo"] for h in r1["heads"])  # every head, not heads[0]


def test_deflation_uses_honest_n_and_prior_trials_make_it_stricter(planted, tmp_path):
    res, (bars, f, c) = planted
    log = tmp_path / "t.jsonl"
    for i in range(7):  # foreign trials already in the log are NOT part of this run's N
        trials.log_trial("other", {"i": i}, log_path=log)
    base = pm.run_premise_test(c, f, bars, config=CFG, log_path=log)
    assert base["rule1"]["n_trials_run"] == res["rule1"]["n_trials_run"] and trials.count_trials(log_path=log) == 7 + base["rule1"]["n_trials_run"]
    big = pm.run_premise_test(c, f, bars, config=CFG, log_path=tmp_path / "big.jsonl", prior_trials=10**6)
    for h0, h1 in zip(base["rule1"]["heads"], big["rule1"]["heads"]):
        assert h1["n_trials"] == h0["n_trials"] + 10**6 and h1["sr0"] > h0["sr0"] and h1["dsr"] < h0["dsr"]


def test_every_placebo_draw_is_its_own_logged_trial_with_a_return_series(planted, tmp_path):
    _, (bars, f, c) = planted
    log = tmp_path / "t.jsonl"
    pm.run_premise_test(c, f, bars, config=pm.PremiseConfig(**{**CFG.__dict__, "heads": ("logit",)}), log_path=log)
    draws = [r for r in trials.read_trials(log_path=log) if r["params"]["variant"] == "placebo_draw"]
    assert sorted(r["params"]["draw"] for r in draws) == list(range(CFG.n_placebo))
    assert all(r["returns"] and len(r["returns"]) > 20 for r in draws)


def test_era_split_reports_effect_ci_and_sign_agreement_by_fold_test_start(tmp_path):
    bars, f, c = T.make_market(seed=1, beta=0.5, days=620, start=dt.datetime(2012, 3, 5, tzinfo=UTC))
    res = pm.run_premise_test(c, f, bars, config=CFG, log_path=tmp_path / "t.jsonl")
    cut = pm.ERA_CUT.isoformat()
    n_pre = sum(x["test_start"] < cut for x in res["folds"])
    for h in res["rule1"]["heads"]:
        assert h["era"]["pre"]["n_folds"] == n_pre >= 2 and h["era"]["post"]["n_folds"] == len(res["folds"]) - n_pre >= 2
        assert h["era"]["pre"]["delta"] > 0 and h["era"]["post"]["delta"] > 0 and h["era"]["pre"]["lo"] is not None
        assert h["era_same_sign"] is True
    assert res["rule1"]["era_same_sign_all"] is True and pm.premise_verdict(res)["era_same_sign"] is True


def test_legacy_table_level_placebo_is_never_credited(tmp_path):
    bars, f, c = T.make_market(seed=0, beta=0.5)
    cfg = pm.PremiseConfig(**{**CFG.__dict__, "placebo_method": "circular_shift", "heads": ("logit",)})
    res = pm.run_premise_test(c, f, bars, config=cfg, log_path=tmp_path / "t.jsonl")
    assert res["rule1"]["rule1_pass"] is False and any("table-level" in x for x in res["rule1"]["reasons"])


# ----------------------------------------------------------------------------- B3: event-conditioned null calibration (bias.py modes A, B)


def _event_market(mode, seed):
    bars, c = None, None
    bars, _, c = T.make_market(seed=seed, days=420, k=1, beta=0.0)  # label independent of everything
    rng = np.random.default_rng(100 + seed)
    n = bars.height
    ts = bars["ts_close"]
    rows = np.searchsorted(ts.to_numpy(), c["known_at"].to_numpy())
    isc = np.zeros(n, bool)
    isc[rows] = True
    if mode == "A":  # concepts degenerate at candidate rows (setup-defining flags), noisy elsewhere
        cols = {f"c{j}": np.where(isc, 1.0, rng.standard_normal(n)) for j in range(10)}
    else:  # "B": concepts rich at candidate rows, ~0 elsewhere
        cols = {f"c{j}": np.where(isc, rng.standard_normal(n), 0.0) for j in range(10)}
    return bars, pl.DataFrame({"ts_close": ts, **cols}), c


def _calibrate(mode, seeds, tmp_path):
    cfg = pm.PremiseConfig(n_placebo=8, n_boot=300, min_train=100, heads=("logit",))
    rej, passed, deltas = 0, 0, []
    for s in seeds:
        bars, f, c = _event_market(mode, s)
        res = pm.run_premise_test(c, f, bars, config=cfg, log_path=tmp_path / f"{mode}{s}.jsonl")
        ci = res["comparisons"]["logit"]["concepts_vs_placebo"]["logloss"]
        rej += int(ci["lo"] > 0 or ci["hi"] < 0)  # two-sided, nominal 5%, undeflated
        passed += int(res["rule1"]["rule1_pass"])
        deltas.append(ci["delta"])
    return rej, passed, float(np.mean(deltas))


def _binom_ub(n, p=0.05, q=0.999):
    from math import comb

    c = 0.0
    for k in range(n + 1):
        c += comb(n, k) * p**k * (1 - p) ** (n - k)
        if c >= q:
            return k
    return n


@pytest.mark.parametrize("mode", ["A", "B"])
def test_event_conditioned_null_has_nominal_false_positive_and_no_false_fail_bias(mode, tmp_path):
    """Before the fix (table-level roll): mode A 8/8 false passes, mode B 7/8 false fails (two-sided CI excluded 0 in
    the wrong direction). With the candidate-row placebo the undeflated two-sided rejection rate stays inside a binomial
    band around 5%, the deflated rule never passes, and the mean effect is ~0 (no systematic sign)."""
    n = 8
    rej, passed, mean_delta = _calibrate(mode, range(n), tmp_path)
    assert rej <= _binom_ub(n, 0.05) + 1, (mode, rej)
    assert passed == 0 and abs(mean_delta) < 0.003, (mode, passed, mean_delta)


@pytest.mark.skipif(not os.environ.get("TCN_SLOW_TESTS"), reason="heavier calibration; set TCN_SLOW_TESTS=1")
@pytest.mark.parametrize("mode", ["A", "B"])
def test_event_conditioned_null_calibration_many_seeds(mode, tmp_path):
    n = 40
    rej, passed, mean_delta = _calibrate(mode, range(n), tmp_path)
    assert rej <= _binom_ub(n, 0.05) and passed <= 1 and abs(mean_delta) < 0.002


def test_candidate_roll_preserves_marginals_strata_and_destroys_label_alignment():
    rng = np.random.default_rng(0)
    Xc = rng.standard_normal((400, 4))
    st = np.arange(400) % 2
    out = pm.placebo_candidate_block(Xc, st, np.random.default_rng(1))
    for s in (0, 1):
        assert np.array_equal(np.sort(out[st == s], axis=0), np.sort(Xc[st == s], axis=0))  # same values, same stratum
    assert (out != Xc).all(axis=1).mean() > 0.9


# ----------------------------------------------------------------------------- S1: prior-based ridge strength


def test_default_l2_follows_the_prior_and_is_overridable():
    r = np.random.default_rng(0).standard_normal(1000) * 2.0
    assert pm.default_l2("ridge", 600, r, pm.PremiseConfig()) == pytest.approx(np.var(r) * 600 / 0.05)
    assert pm.default_l2("logit", 600, r, pm.PremiseConfig()) == pytest.approx(2400.0)
    assert pm.default_l2("ridge", 600, r, pm.PremiseConfig(l2=7.0)) == 7.0


def test_wide_concept_table_does_not_overfit_the_ridge_head(tmp_path):
    """Pre-fix l2=20 with ~600 columns gave OOS mse 2.5x the context-only head (ridge_l2.py). With the prior, wide noise
    concepts stay within 15% of context-only."""
    bars, f, c = T.make_market(seed=0, days=300, k=120, beta=0.0)
    cfg = pm.PremiseConfig(n_placebo=3, n_boot=200, min_train=100, heads=("ridge",))
    res = pm.run_premise_test(c, f, bars, config=cfg, log_path=tmp_path / "t.jsonl")
    v = res["variants"]
    assert v["ridge/concepts"]["mean"]["mse"] < 1.15 * v["ridge/context"]["mean"]["mse"]


# ----------------------------------------------------------------------------- S2: cluster bootstrap


def test_cluster_bootstrap_is_wider_than_iid_when_units_share_a_cluster_effect():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(30), 20)
    v = rng.standard_normal(30)[g] + 0.1 * rng.standard_normal(600)
    cb = pm.cluster_bootstrap(v, g, np.random.default_rng(1), 2000, 0.05)
    ib = pm.paired_bootstrap(v, np.random.default_rng(1), 2000, 0.05)
    assert (cb["hi"] - cb["lo"]) > 2.5 * (ib["hi"] - ib["lo"]) and cb["n_clusters"] == 30 and cb["delta"] == pytest.approx(v.mean())
    assert pm.cluster_bootstrap(np.array([np.nan]), np.array([1]), rng, 10, 0.05)["delta"] is None
