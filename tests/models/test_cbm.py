import datetime as dt
import json

import numpy as np
import polars as pl
import pytest
import torch

torch.set_num_threads(1)

from tcn_alpha.models import cbm
from tcn_alpha.models.contract import check_oos, synthetic_dataset
from tcn_alpha.validation.cv import walk_forward_folds

CFG = cbm.Config(channels=12, dilations=(1, 2, 4), head_hidden=8, epochs=15, patience=5, lr=8e-3, batch_size=256)
# concept recovery needs longer training than the cheap smoke config: no dropout, heavier concept loss, no early stop
CFG_REC = cbm.Config(channels=12, dilations=(1, 2, 4), head_hidden=8, epochs=30, patience=30, lr=8e-3, batch_size=256,
                     dropout=0.0, lam=3.0)


def folds_for(ds, n_folds=3):
    t0 = ds.meta["t0"].min()
    span = (ds.meta["t0"].max() - t0) / (n_folds + 2)
    return list(walk_forward_folds(ds.meta, test_span=span, first_test_start=t0 + 2 * span, min_train=100))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    ds = synthetic_dataset(1500, signal=2.0)
    log = tmp_path_factory.mktemp("t") / "trials.jsonl"
    res = cbm.cbm_oos(ds, folds_for(ds), config=CFG_REC, log_path=log)
    return ds, res, log


def test_signal_recovered_and_schema(run):
    ds, res, _ = run
    check_oos(res.frame)
    assert set(res.frame["model"]) == {"cbm"}
    assert cbm.auc(res.frame["y"].to_numpy(), res.frame["p"].to_numpy()) > 0.62
    c0 = res.diagnostics["concepts"]["0"]["c0"]
    assert c0["metric"] == "r2" and c0["corr"] > 0.8
    # leakage / dependence: head reads only units + context
    dep = res.diagnostics["dependence"]["0"]
    assert dep["auc_perm_units"] < dep["auc"] - 0.05
    assert abs(dep["auc_perm_context"] - dep["auc"]) < 0.05


def test_one_trial_logged(run):
    _, res, log = run
    recs = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(recs) == 1 and recs[0]["experiment"] == "p4_3/cbm"
    assert recs[0]["params"]["seeds"] == [0] and "oos_auc" in recs[0]["metrics"]
    assert "concepts" in recs[0]["metrics"]["diagnostics"]


def test_head_has_no_skip_path():
    net = cbm._Net(6, 8, 5, cbm.Config())
    assert net.head[0].in_features == 8 + 5
    assert 20_000 < cbm.n_params(net) < 100_000


def test_no_signal_is_chance(tmp_path):
    ds = synthetic_dataset(1500, signal=0.0, seed=3)
    oos = cbm.fit_predict_oos(ds, folds_for(ds), config=CFG, log_path=tmp_path / "t.jsonl")
    assert abs(cbm.auc(oos["y"].to_numpy(), oos["p"].to_numpy()) - 0.5) < 0.06


def test_determinism(tmp_path):
    ds = synthetic_dataset(600, signal=2.0)
    cfg = cbm.Config(channels=8, dilations=(1, 2), head_hidden=4, epochs=3)
    f = folds_for(ds, 2)[:1]
    a = cbm.fit_predict_oos(ds, f, config=cfg, log_path=tmp_path / "t.jsonl")
    b = cbm.fit_predict_oos(ds, f, config=cfg, log_path=tmp_path / "t.jsonl")
    assert a["p"].to_list() == b["p"].to_list()


def test_test_rows_never_used_in_fit(tmp_path):
    """Poison every test row (windows, context, concepts, outcome weights/labels) -> the fitted weights are
    unchanged: scaling, early stopping and training never read them."""
    ds = synthetic_dataset(600, signal=2.0)
    fo = folds_for(ds, 2)[0]
    cfg = cbm.Config(channels=8, dilations=(1, 2), head_hidden=4, epochs=4)
    test = np.array(fo.test)
    w, c, k = ds.windows.copy(), ds.context.copy(), ds.concepts.copy()
    w[test], c[test], k[test] = 1e6, -1e6, np.nan
    meta = ds.meta.with_columns(
        pl.when(pl.Series(np.isin(np.arange(ds.meta.height), test))).then(-1).otherwise(pl.col("label")).cast(pl.Int8).alias("label"),
        pl.when(pl.Series(np.isin(np.arange(ds.meta.height), test))).then(1e6).otherwise(pl.col("weight")).alias("weight"))
    pois = type(ds)(meta, k, c, w, ds.concept_names, ds.context_names, ds.window_features)
    m1 = cbm.fit(ds, fo.train, cfg=cfg, seed=1)
    m2 = cbm.fit(pois, fo.train, cfg=cfg, seed=1)
    for (n, p1), (_, p2) in zip(m1.net.state_dict().items(), m2.net.state_dict().items()):
        assert torch.equal(p1, p2), n
    assert m1.epochs_run == m2.epochs_run


def test_inner_validation_is_tail_and_purged():
    ds = synthetic_dataset(600)
    fo = folds_for(ds, 2)[0]
    fit_rows, val_rows = cbm._split_fit_val(ds, np.array(fo.train), cbm.Config())
    assert fit_rows.max() < val_rows.min() and set(val_rows) <= set(fo.train)
    assert (ds.meta["t1"].to_numpy()[fit_rows] < ds.meta["t0"].to_numpy()[val_rows].min()).all()


def test_pretrain_encoder_roundtrip(tmp_path):
    other = synthetic_dataset(400, signal=0.0, seed=9)
    cfg = cbm.Config(channels=8, dilations=(1, 2), head_hidden=4, epochs=3)
    st = cbm.pretrain_encoder(other, cfg=cfg)
    ds = synthetic_dataset(600, signal=2.0)
    oos = cbm.fit_predict_oos(ds, folds_for(ds, 2)[:1], config=cfg, log_path=tmp_path / "t.jsonl", init_state=st)
    check_oos(oos)
