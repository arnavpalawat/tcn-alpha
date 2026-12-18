"""P4.5 ensemble + calibration on OOS prediction frames only (contract.OOS_SCHEMA).

Walk-forward rule shared by the stacker and the calibrator: predictions for fold k are made by a model fit on
rows with fold < k ONLY (never the same fold, never later folds). Fold ids must therefore be chronological
(ascending fold id == ascending time). Rows of the first fold have no earlier data, so they get a null
prediction (p_ens / p_cal null); downstream, a null p_ens means abstain and a null p_cal means size 0.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from tcn_alpha.models.contract import check_oos

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def combine(oos_frames: list[pl.DataFrame], *, method: str = "mean", abstain_sd: float | None = None,
            min_train: int = 50) -> pl.DataFrame:
    """One row per candidate: candidate_id, known_at, fold, y, ret_R, p_ens, n_models, sd, abstain.

    A member is a (model, seed) pair. sd = population std of member p across members (0 for one member).
    abstain = p_ens is null, or (abstain_sd is not None and sd > abstain_sd).
    method="mean": p_ens = mean member p.
    method="stack": logistic stacker on member logits, walk-forward (fold k fit on folds < k); first fold null.
    Stacking needs every candidate scored by the same member set; candidates missing a member get null p_ens.
    Stacker training rows with fewer than `min_train` rows or a single class give null."""
    if method not in ("mean", "stack"):
        raise ValueError(f"unknown method {method!r}")
    if not oos_frames:
        raise ValueError("no oos frames")
    df = pl.concat(oos_frames)
    check_oos(df)
    df = df.with_columns(pl.format("{}|{}", pl.col("model"), pl.col("seed")).alias("member"))
    cand = (df.group_by("candidate_id", maintain_order=True)
              .agg(pl.col("known_at").first(), pl.col("fold").first(), pl.col("y").first(), pl.col("ret_R").first(),
                   pl.col("p").mean().alias("_mean"), pl.col("p").std(ddof=0).alias("sd"),
                   pl.len().alias("n_models"), pl.col("fold").n_unique().alias("_nf")))
    if (cand["_nf"] > 1).any():
        raise ValueError("a candidate appears in more than one fold")
    cand = cand.sort("known_at", "candidate_id")
    if method == "mean":
        cand = cand.with_columns(pl.col("_mean").alias("p_ens"))
    else:
        wide = df.pivot(on="member", index="candidate_id", values="p")
        members = sorted(c for c in wide.columns if c != "candidate_id")
        wide = cand.select("candidate_id").join(wide, on="candidate_id", how="left")
        x = _logit(wide.select(members).to_numpy().astype(float))
        complete = ~np.isnan(x).any(axis=1)
        fold = cand["fold"].to_numpy()
        y = cand["y"].to_numpy()
        out = np.full(cand.height, np.nan)
        for k in np.unique(fold):
            tr = (fold < k) & complete
            te = (fold == k) & complete
            if tr.sum() < min_train or len(np.unique(y[tr])) < 2 or not te.any():
                continue
            lr = LogisticRegression(C=1.0).fit(x[tr], y[tr])
            out[te] = lr.predict_proba(x[te])[:, 1]
        cand = cand.with_columns(pl.Series("p_ens", out).fill_nan(None))
    ab = pl.col("p_ens").is_null()
    if abstain_sd is not None:
        ab = ab | (pl.col("sd") > abstain_sd)
    return cand.with_columns(ab.alias("abstain")).select(
        "candidate_id", "known_at", "fold", "y", "ret_R", "p_ens", pl.col("n_models").cast(pl.Int32), "sd", "abstain")


def calibrate(frame: pl.DataFrame, *, p_col: str = "p_ens", min_train: int = 50) -> pl.DataFrame:
    """Adds p_cal: isotonic (monotone non-decreasing, clipped to the training range) calibration of `p_col`
    against y, fit walk-forward (fold k uses rows with fold < k only). First fold, rows with null p_col, and
    folds with < min_train usable earlier rows or a single class get null p_cal."""
    fold = frame["fold"].to_numpy()
    p = frame[p_col].to_numpy().astype(float)  # nulls -> nan
    y = frame["y"].to_numpy()
    ok = ~np.isnan(p)
    out = np.full(frame.height, np.nan)
    for k in np.unique(fold):
        tr = (fold < k) & ok
        te = (fold == k) & ok
        if tr.sum() < min_train or len(np.unique(y[tr])) < 2 or not te.any():
            continue
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p[tr], y[tr])
        out[te] = iso.predict(p[te])
    return frame.with_columns(pl.Series("p_cal", out).fill_nan(None))
