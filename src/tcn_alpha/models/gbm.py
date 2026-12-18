"""P4.2: logistic and LightGBM baselines on concept + context features -> OOS predictions per fold.

`fit_predict_oos` fits one model per fold on the train rows only and predicts the test rows, returning an
`contract.OOS_SCHEMA` frame. Exactly ONE trial is logged per call (so the run counts toward DSR N): returns are
the per-candidate ret_R of the threshold policy `p > 0.5` (else 0) in known_at order; OOS log-loss/AUC go in metrics.

Nothing here may be run on real data before Gate 2 (d-d3c6); tests use `contract.synthetic_dataset`.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl

from tcn_alpha.models import contract
from tcn_alpha.validation import trials
from tcn_alpha.validation.cv import Fold

LOGIT_DEFAULTS: dict[str, Any] = {"C": 0.1, "max_iter": 500}
LGBM_DEFAULTS: dict[str, Any] = {
    "num_leaves": 15, "min_data_in_leaf": 50, "feature_fraction": 0.8, "learning_rate": 0.03,
    "max_rounds": 500, "early_stopping_rounds": 50, "val_frac": 0.2, "embargo_hours": 2.0,
    "lambda_l2": 1.0, "bagging_fraction": 0.8, "bagging_freq": 1,
}
THRESHOLD = 0.5


def features(ds: contract.Dataset) -> np.ndarray:
    return np.hstack([ds.concepts, ds.context]).astype(np.float64)


class LogitPrep:
    """Median imputation + standardisation + missing indicators, every statistic fitted on the TRAIN rows only."""

    def fit(self, x: np.ndarray) -> LogitPrep:
        with np.errstate(all="ignore"):
            med = np.nanmedian(x, axis=0)
        self.median_ = np.where(np.isfinite(med), med, 0.0)
        filled = np.where(np.isnan(x), self.median_, x)
        self.mean_ = filled.mean(axis=0)
        sd = filled.std(axis=0)
        self.scale_ = np.where(sd > 1e-12, sd, 1.0)
        self.missing_cols_ = np.where(np.isnan(x).any(axis=0))[0]
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        filled = np.where(np.isnan(x), self.median_, x)
        z = (filled - self.mean_) / self.scale_
        ind = np.isnan(x[:, self.missing_cols_]).astype(np.float64)
        return np.hstack([z, ind])


def _fit_predict_logit(xtr, ytr, wtr, xte, cfg: dict, seed: int) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    if len(np.unique(ytr)) < 2:
        return np.full(len(xte), float(np.average(ytr, weights=wtr)))
    prep = LogitPrep().fit(xtr)
    clf = LogisticRegression(penalty="l2", C=cfg["C"], max_iter=cfg["max_iter"], random_state=seed)
    clf.fit(prep.transform(xtr), ytr, sample_weight=wtr)
    return clf.predict_proba(prep.transform(xte))[:, 1]


def inner_split(meta: pl.DataFrame, train: Sequence[int], val_frac: float, embargo: dt.timedelta):
    """Purged early-stopping split inside a train fold: the last `val_frac` (by time) is validation; fit rows whose
    label end + embargo reaches the validation start are dropped. Returns (fit_rows, val_rows) as row positions."""
    tr = np.sort(np.asarray(train, dtype=np.int64))
    n_val = max(1, int(round(len(tr) * val_frac)))
    val, head = tr[-n_val:], tr[:-n_val]
    if len(head) == 0:
        return head, val
    val_start = meta["t0"][int(val[0])]
    t1 = meta["t1"].gather(head.tolist())
    keep = (t1 + embargo < val_start).to_numpy()
    return head[keep], val


def _fit_predict_lgbm(ds, xall, w, train, test, cfg: dict, seed: int) -> np.ndarray:
    import lightgbm as lgb  # lazy: optional dependency

    y = ds.y
    fit, val = inner_split(ds.meta, train, cfg["val_frac"], dt.timedelta(hours=cfg["embargo_hours"]))
    tr = np.asarray(train, dtype=np.int64)
    if len(np.unique(y[tr])) < 2 or len(np.unique(y[fit])) < 2 or len(np.unique(y[val])) < 2:
        return np.full(len(test), float(np.average(y[tr], weights=w[tr])))
    params = {
        "objective": "binary", "metric": "binary_logloss", "verbosity": -1, "seed": seed,
        "num_leaves": cfg["num_leaves"], "min_data_in_leaf": cfg["min_data_in_leaf"],
        "feature_fraction": cfg["feature_fraction"], "learning_rate": cfg["learning_rate"],
        "lambda_l2": cfg["lambda_l2"], "bagging_fraction": cfg["bagging_fraction"], "bagging_freq": cfg["bagging_freq"],
        "deterministic": True, "force_row_wise": True, "num_threads": 1,
    }
    dfit = lgb.Dataset(xall[fit], label=y[fit], weight=w[fit])
    dval = lgb.Dataset(xall[val], label=y[val], weight=w[val], reference=dfit)
    booster = lgb.train(params, dfit, num_boost_round=cfg["max_rounds"], valid_sets=[dval],
                        callbacks=[lgb.early_stopping(cfg["early_stopping_rounds"], verbose=False)])
    return booster.predict(xall[np.asarray(test, dtype=np.int64)], num_iteration=booster.best_iteration)


def fit_predict_oos(ds: contract.Dataset, folds: list[Fold], *, model: str, config: dict | None = None,
                    seeds: Sequence[int] = (0,), log_path: Path, experiment: str | None = None) -> pl.DataFrame:
    if model not in ("logit", "lgbm"):
        raise ValueError(f"model must be 'logit' or 'lgbm', got {model!r}")
    if log_path is None:
        raise ValueError("log_path is required (no default project log)")
    defaults = LOGIT_DEFAULTS if model == "logit" else LGBM_DEFAULTS
    unknown = set(config or {}) - set(defaults)
    if unknown:
        raise ValueError(f"unknown {model} config keys {sorted(unknown)}")
    cfg = {**defaults, **(config or {})}
    experiment = experiment or f"p4_2/{model}"
    seeds = tuple(int(s) for s in seeds)

    x = features(ds)
    y = ds.y
    w = ds.meta["weight"].to_numpy()
    parts = []
    for f in folds:
        tr = np.asarray(f.train, dtype=np.int64)
        te = np.asarray(f.test, dtype=np.int64)
        if len(tr) == 0 or len(te) == 0:
            raise ValueError(f"fold {f.index} has an empty train or test set")
        if np.intersect1d(tr, te).size:
            raise ValueError(f"fold {f.index}: train and test overlap")
        for seed in seeds:
            if model == "logit":
                p = _fit_predict_logit(x[tr], y[tr], w[tr], x[te], cfg, seed)
            else:
                p = _fit_predict_lgbm(ds, x, w, tr, te, cfg, seed)
            sub = ds.meta[te].select("candidate_id", "known_at", "ret_R").with_columns(
                pl.lit(f.index, pl.Int32).alias("fold"), pl.lit(model).alias("model"),
                pl.lit(seed, pl.Int32).alias("seed"), pl.Series("p", np.clip(p, 0.0, 1.0), pl.Float64),
                pl.Series("y", y[te], pl.Int8))
            parts.append(sub.select(list(contract.OOS_SCHEMA)))
    oos = pl.concat(parts)
    contract.check_oos(oos)

    # One trial per call: threshold policy on the seed-averaged p, in known_at order.
    avg = oos.group_by("candidate_id").agg(pl.col("p").mean(), pl.col("known_at").first(),
                                           pl.col("ret_R").first(), pl.col("y").first()).sort("known_at", "candidate_id")
    pa = avg["p"].to_numpy()
    ya = avg["y"].to_numpy()
    returns = np.where(pa > THRESHOLD, avg["ret_R"].to_numpy(), 0.0)
    metrics = {"oos_logloss": _logloss(ya, pa), "oos_auc": _auc(ya, pa), "n_oos": int(len(pa)),
               "n_taken": int((pa > THRESHOLD).sum())}
    trials.log_trial(experiment, {"model": model, "config": cfg, "seeds": list(seeds), "n_folds": len(folds)},
                     folds=[f.index for f in folds], returns=returns.tolist(), metrics=metrics, log_path=log_path)
    return oos


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    q = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p))
