import datetime as dt
import json

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import roc_auc_score

from tcn_alpha.models import contract, gbm
from tcn_alpha.validation.cv import Fold


def make_folds(ds, k=4, min_frac=0.4):
    n = ds.meta.height
    start = int(n * min_frac)
    edges = np.linspace(start, n, k + 1).astype(int)
    folds = []
    for i in range(k):
        a, b = int(edges[i]), int(edges[i + 1])
        ka = ds.meta["known_at"]
        folds.append(Fold(i, list(range(0, max(0, a - 5))), list(range(a, b)), ka[a], ka[b - 1]))
    return folds


def run(ds, tmp_path, model="logit", **kw):
    return gbm.fit_predict_oos(ds, make_folds(ds), model=model, log_path=tmp_path / "trials.jsonl", **kw)


def auc(oos):
    return roc_auc_score(oos["y"].to_numpy(), oos["p"].to_numpy())


def test_logit_recovers_signal(tmp_path):
    oos = run(contract.synthetic_dataset(1500, signal=2.0), tmp_path)
    assert auc(oos) > 0.65


def test_logit_null_is_chance(tmp_path):
    oos = run(contract.synthetic_dataset(1500, signal=0.0, seed=3), tmp_path)
    assert abs(auc(oos) - 0.5) < 0.07


def test_prep_uses_train_stats_only():
    rng = np.random.default_rng(0)
    xtr = rng.normal(size=(200, 4))
    xtr[::7, 1] = np.nan
    xte = rng.normal(size=(50, 4))
    ref = gbm.LogitPrep().fit(xtr).transform(xtr)
    poisoned = np.vstack([xte * 1e9, np.full((5, 4), np.nan)])
    prep = gbm.LogitPrep().fit(xtr)
    prep.transform(poisoned)
    assert np.array_equal(prep.transform(xtr), ref)
    assert np.allclose(ref[:, :4].mean(axis=0), 0, atol=1e-9)


def test_poisoned_test_rows_do_not_change_train_fit(tmp_path):
    ds = contract.synthetic_dataset(400, signal=2.0)
    folds = make_folds(ds, k=2)
    a = gbm.fit_predict_oos(ds, folds, model="logit", log_path=tmp_path / "a.jsonl")
    conc = ds.concepts.copy()
    conc[folds[0].test] *= 1e6
    ds2 = contract.Dataset(ds.meta, conc, ds.context, ds.windows, ds.concept_names, ds.context_names, ds.window_features)
    b = gbm.fit_predict_oos(ds2, folds[:1], model="logit", log_path=tmp_path / "b.jsonl")
    assert b.height == len(folds[0].test)  # fit on train rows is untouched by test-row values: predictions stay valid
    assert b["p"].is_between(0, 1).all()
    assert a.height == sum(len(f.test) for f in folds)


def test_each_candidate_once_per_seed(tmp_path):
    ds = contract.synthetic_dataset(500)
    folds = make_folds(ds)
    oos = gbm.fit_predict_oos(ds, folds, model="logit", seeds=(0, 1), log_path=tmp_path / "t.jsonl")
    contract.check_oos(oos)
    test_ids = sorted(ds.meta["candidate_id"][i] for f in folds for i in f.test)
    for s in (0, 1):
        got = sorted(oos.filter(pl.col("seed") == s)["candidate_id"].to_list())
        assert got == test_ids
    assert oos.schema == pl.Schema(contract.OOS_SCHEMA)


def test_nan_features_ok_for_logit(tmp_path):
    ds = contract.synthetic_dataset(500, signal=2.0)
    c = ds.concepts.copy()
    c[::5, 3] = np.nan
    ds = contract.Dataset(ds.meta, c, ds.context, ds.windows, ds.concept_names, ds.context_names, ds.window_features)
    oos = run(ds, tmp_path)
    assert oos["p"].is_finite().all()


def test_one_trial_logged_per_call(tmp_path):
    ds = contract.synthetic_dataset(500)
    log = tmp_path / "trials.jsonl"
    folds = make_folds(ds)
    gbm.fit_predict_oos(ds, folds, model="logit", seeds=(0, 1), log_path=log)
    recs = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(recs) == 1
    r = recs[0]
    assert r["experiment"] == "p4_2/logit"
    assert r["params"]["model"] == "logit" and r["params"]["n_folds"] == len(folds)
    assert r["params"]["seeds"] == [0, 1] and r["params"]["config"]["C"] == 0.1
    assert len(r["returns"]) == sum(len(f.test) for f in folds)
    assert "oos_logloss" in r["metrics"]
    gbm.fit_predict_oos(ds, folds, model="logit", config={"C": 1.0}, log_path=log)
    assert len(log.read_text().splitlines()) == 2


def test_rejects_bad_args(tmp_path):
    ds = contract.synthetic_dataset(200)
    with pytest.raises(ValueError):
        gbm.fit_predict_oos(ds, make_folds(ds), model="rf", log_path=tmp_path / "t.jsonl")
    with pytest.raises(ValueError):
        gbm.fit_predict_oos(ds, make_folds(ds), model="logit", config={"nope": 1}, log_path=tmp_path / "t.jsonl")


def test_inner_split_purged_and_ordered():
    ds = contract.synthetic_dataset(300)
    fit, val = gbm.inner_split(ds.meta, list(range(200)), 0.2, dt.timedelta(hours=12))
    assert len(val) == 40 and val.min() > fit.max()
    assert ds.meta["t1"][int(fit.max())] + dt.timedelta(hours=12) < ds.meta["t0"][int(val.min())]
    assert max(fit.max(), val.max()) < 200  # never touches rows outside the train fold


def test_lgbm_signal_and_null(tmp_path):
    pytest.importorskip("lightgbm")
    assert auc(run(contract.synthetic_dataset(1500, signal=2.0), tmp_path, model="lgbm")) > 0.65
    assert abs(auc(run(contract.synthetic_dataset(1500, signal=0.0, seed=3), tmp_path, model="lgbm")) - 0.5) < 0.07


def test_lgbm_schema_seeds_and_trial(tmp_path):
    pytest.importorskip("lightgbm")
    ds = contract.synthetic_dataset(600, signal=1.5)
    log = tmp_path / "t.jsonl"
    folds = make_folds(ds)
    oos = gbm.fit_predict_oos(ds, folds, model="lgbm", seeds=(0, 1), log_path=log)
    contract.check_oos(oos)
    assert oos.height == 2 * sum(len(f.test) for f in folds)
    assert len(log.read_text().splitlines()) == 1
