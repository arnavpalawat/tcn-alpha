import json

import numpy as np

import torch

torch.set_num_threads(1)

from tcn_alpha.models import cbm, unconstrained as U
from tcn_alpha.models.contract import check_oos, synthetic_dataset
from tcn_alpha.validation.cv import walk_forward_folds

CFG = cbm.Config(channels=12, dilations=(1, 2, 4), head_hidden=8, epochs=10, patience=5, lr=8e-3, batch_size=256)


def folds_for(ds, n_folds=3):
    t0 = ds.meta["t0"].min()
    span = (ds.meta["t0"].max() - t0) / (n_folds + 2)
    return list(walk_forward_folds(ds.meta, test_span=span, first_test_start=t0 + 2 * span, min_train=100))


def test_param_count_matches_cbm():
    ds = synthetic_dataset(100)
    for cfg in (cbm.Config(), CFG):
        h = U.matched_head_hidden(ds, cfg)
        args = (ds.windows.shape[2], ds.concepts.shape[1], ds.context.shape[1], cfg)
        a = cbm.n_params(cbm._Net(*args, bottleneck=True))
        b = cbm.n_params(cbm._Net(*args, bottleneck=False, head_hidden=h))
        assert abs(b - a) / a < 0.10


def test_oos_logged_and_concept_correlation(tmp_path):
    ds = synthetic_dataset(1500, signal=2.0)
    log = tmp_path / "t.jsonl"
    res = U.unconstrained_oos(ds, folds_for(ds), config=CFG, log_path=log)
    check_oos(res.frame)
    assert set(res.frame["model"]) == {"unconstrained"}
    assert cbm.auc(res.frame["y"].to_numpy(), res.frame["p"].to_numpy()) > 0.62
    recs = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(recs) == 1 and recs[0]["experiment"] == "p4_4/unconstrained"
    fo = folds_for(ds)[1]
    m = cbm.fit(ds, fo.train, cfg=CFG, bottleneck=False, head_hidden=U.matched_head_hidden(ds, CFG))
    cc = U.concept_correlation(m, ds.take(fo.test))
    assert set(cc) == set(ds.concept_names) and all(0 <= v <= 1 + 1e-6 for v in cc.values())
    assert cc["c0"] > 0.3
