"""P4.4 unconstrained control: same TCN trunk and head family as the CBM, but no concept bottleneck.

The head reads the trunk's last-step features (+ context) directly; no concept readout, no concept loss.
The head width is chosen so total parameters match the CBM's within a few percent (`matched_head_hidden`).
`concept_correlation` asks how much the hidden units nevertheless line up with the detector concepts.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from tcn_alpha.models.cbm import Config, FittedModel, OOSResult, _Net, n_params, run_oos
from tcn_alpha.models.contract import Dataset


def matched_head_hidden(ds: Dataset, cfg: Config | None = None) -> int:
    """Head width whose unconstrained net has the parameter count closest to the CBM's."""
    cfg = cfg or Config()
    args = (ds.windows.shape[2], ds.concepts.shape[1], ds.context.shape[1], cfg)
    target = n_params(_Net(*args, bottleneck=True))
    return min(range(1, 257), key=lambda h: abs(n_params(_Net(*args, bottleneck=False, head_hidden=h)) - target))


def unconstrained_oos(ds: Dataset, folds, *, config: Config | None = None, seeds=(0,), log_path=None,
                      device: str = "cpu", experiment: str = "p4_4/unconstrained") -> OOSResult:
    cfg = config or Config()
    return run_oos(ds, folds, model_name="unconstrained", bottleneck=False, head_hidden=matched_head_hidden(ds, cfg),
                   config=cfg, seeds=seeds, log_path=log_path, device=device, experiment=experiment)


def fit_predict_oos(ds: Dataset, folds, *, config: Config | None = None, seeds=(0,), log_path=None,
                    device: str = "cpu", experiment: str = "p4_4/unconstrained") -> pl.DataFrame:
    """OOS frame (model="unconstrained"); logs ONE trial."""
    return unconstrained_oos(ds, folds, config=config, seeds=seeds, log_path=log_path, device=device,
                             experiment=experiment).frame


def concept_correlation(model: FittedModel, ds: Dataset) -> dict[str, float]:
    """Per concept: max over hidden units of |Pearson corr| with the concept (NaN targets masked)."""
    h = model.hidden_units(ds)
    out = {}
    for j, name in enumerate(ds.concept_names):
        t = ds.concepts[:, j].astype(np.float64)
        m = ~np.isnan(t)
        if m.sum() < 3 or t[m].std() == 0:
            out[name] = float("nan")
            continue
        tc = t[m] - t[m].mean()
        hc = h[m] - h[m].mean(0)
        sd = hc.std(0) * tc.std()
        ok = sd > 1e-12
        corr = (hc * tc[:, None]).mean(0)[ok] / sd[ok]
        out[name] = float(np.abs(corr).max()) if ok.any() else 0.0
    return out
