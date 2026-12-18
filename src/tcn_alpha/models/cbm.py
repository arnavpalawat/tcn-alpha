"""P4.3 concept-bottleneck TCN (PLAN s5): window -> causal TCN -> C concept units -> decision head -> P(TP).

Architecture
- Encoder: dilated causal Conv1d residual blocks over (F, L); the LAST time step of the trunk output (causal: it
  sees only data up to known_at) is read out linearly to C concept units, one per `Dataset.concept_names`.
- Decision head: sees ONLY the C concept units + standardised context (no skip path from the trunk).
- loss = weighted BCE(outcome; meta.weight) + lam * concept_loss. Concept loss: BCE-with-logits for binary
  concepts (train-fold values within {0,1}), MSE on train-fold-standardised values for continuous ones;
  NaN targets masked.
- Training: AdamW + weight decay + dropout, early stopping on an inner validation slice taken from the END of
  the train fold (rows whose label interval reaches into the slice are purged from the fit set). Scalers (window,
  context, continuous concepts) are fitted on the fit rows of the train fold only. The test fold is touched
  only by `predict`.

`unconstrained.py` reuses `_Net(bottleneck=False)` and everything here except the concept readout/loss.
"""

from __future__ import annotations

import copy
import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F

from tcn_alpha.models.contract import OOS_SCHEMA, Dataset, check_oos
from tcn_alpha.validation.trials import log_trial


@dataclass(frozen=True)
class Config:
    channels: int = 32
    kernel: int = 3
    dilations: tuple[int, ...] = (1, 2, 4, 8)
    head_hidden: int = 16
    dropout: float = 0.1
    lam: float = 1.0  # concept-loss weight
    lr: float = 3e-3
    weight_decay: float = 1e-2
    epochs: int = 30
    patience: int = 5
    batch_size: int = 128
    val_frac: float = 0.2  # inner validation slice (END of the train fold)
    min_val: int = 20


# ---------------------------------------------------------------------------------------------- network
class _Block(nn.Module):
    def __init__(self, cin: int, cout: int, k: int, d: int, p: float):
        super().__init__()
        self.pad = (k - 1) * d
        self.c1 = nn.Conv1d(cin, cout, k, dilation=d)
        self.c2 = nn.Conv1d(cout, cout, k, dilation=d)
        self.drop = nn.Dropout(p)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):  # x (B, C, L); left padding only -> causal
        h = self.drop(F.relu(self.c1(F.pad(x, (self.pad, 0)))))
        h = self.drop(F.relu(self.c2(F.pad(h, (self.pad, 0)))))
        return F.relu(h + self.skip(x))


class _Net(nn.Module):
    """bottleneck=True: trunk -> concept units -> head(concepts, ctx). False: trunk -> head(trunk, ctx)."""

    def __init__(self, n_feat: int, n_concepts: int, n_ctx: int, cfg: Config, *, bottleneck: bool = True,
                 head_hidden: int | None = None):
        super().__init__()
        self.bottleneck, self.n_concepts = bottleneck, n_concepts
        blocks, cin = [], n_feat
        for d in cfg.dilations:
            blocks.append(_Block(cin, cfg.channels, cfg.kernel, d, cfg.dropout))
            cin = cfg.channels
        self.trunk = nn.Sequential(*blocks)
        self.readout = nn.Linear(cfg.channels, n_concepts) if bottleneck else None
        din = (n_concepts if bottleneck else cfg.channels) + n_ctx
        h = head_hidden or cfg.head_hidden
        self.head = nn.Sequential(nn.Linear(din, h), nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(h, 1))

    def features(self, w):  # w (B, L, F) -> trunk features at the last (causal) step (B, channels)
        return self.trunk(w.transpose(1, 2))[:, :, -1]

    def units(self, w):
        """The units the head reads: concept logits (bottleneck) or raw trunk features (unconstrained)."""
        z = self.features(w)
        return self.readout(z) if self.bottleneck else z

    def decide(self, u, ctx):  # the ONLY path to the outcome: units + context
        return self.head(torch.cat([u, ctx], dim=1)).squeeze(1)

    def forward(self, w, ctx):
        u = self.units(w)
        return self.decide(u, ctx), (u if self.bottleneck else None)


def n_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


# ---------------------------------------------------------------------------------------------- scaling
@dataclass
class _Scalers:
    w_mu: np.ndarray
    w_sd: np.ndarray
    c_mu: np.ndarray
    c_sd: np.ndarray
    binary: np.ndarray  # (C,) bool
    k_mu: np.ndarray  # concept standardisation (continuous only; binary: 0/1)
    k_sd: np.ndarray

    @staticmethod
    def fit(ds: Dataset) -> _Scalers:
        """Fitted on `ds` only (the fit rows of the train fold)."""
        w = ds.windows.reshape(-1, ds.windows.shape[2])
        ctx, con = ds.context, ds.concepts
        binary = np.array([bool(np.isin(con[~np.isnan(con[:, j]), j], (0.0, 1.0)).all()) and bool((~np.isnan(con[:, j])).any())
                           for j in range(con.shape[1])])
        k_mu = np.nan_to_num(np.nanmean(np.where(binary, np.nan, con), axis=0))
        k_sd = np.nan_to_num(np.nanstd(np.where(binary, np.nan, con), axis=0), nan=1.0)
        s = lambda a: np.where(np.nan_to_num(a, nan=1.0) < 1e-8, 1.0, np.nan_to_num(a, nan=1.0))  # noqa: E731
        return _Scalers(np.nan_to_num(np.nanmean(w, axis=0)), s(np.nanstd(w, axis=0)),
                        np.nan_to_num(np.nanmean(ctx, axis=0)), s(np.nanstd(ctx, axis=0)),
                        binary, np.where(binary, 0.0, k_mu), np.where(binary, 1.0, s(k_sd)))

    def tensors(self, ds: Dataset, device) -> dict[str, torch.Tensor]:
        w = np.nan_to_num((ds.windows - self.w_mu) / self.w_sd)
        c = np.nan_to_num((ds.context - self.c_mu) / self.c_sd)
        t = (ds.concepts - self.k_mu) / self.k_sd  # NaN kept: masked in the loss
        f = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)  # noqa: E731
        return {"w": f(w), "c": f(c), "t": f(t)}


def _concept_loss(u: torch.Tensor, t: torch.Tensor, binary: torch.Tensor) -> torch.Tensor:
    """Mean over concepts of the per-concept mean loss over non-NaN targets."""
    mask = ~torch.isnan(t)
    tt = torch.nan_to_num(t)
    per = torch.where(binary[None, :], F.binary_cross_entropy_with_logits(u, tt, reduction="none"), (u - tt) ** 2)
    per = (per * mask).sum(0) / mask.sum(0).clamp(min=1)
    return per.mean()


def _seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------------------------- fitting
@dataclass
class FittedModel:
    net: _Net
    scalers: _Scalers
    cfg: Config
    device: str
    epochs_run: int = 0
    best_val: float = float("nan")

    @torch.no_grad()
    def _run(self, ds: Dataset, perm: str | None = None, rng: np.random.Generator | None = None):
        self.net.eval()
        T = self.scalers.tensors(ds, self.device)
        u = self.net.units(T["w"])
        ctx = T["c"]
        if perm == "units":
            u = u[torch.as_tensor(rng.permutation(len(u)), device=u.device)]
        elif perm == "context":
            ctx = ctx[torch.as_tensor(rng.permutation(len(ctx)), device=ctx.device)]
        return self.net.decide(u, ctx), u

    def predict(self, ds: Dataset) -> np.ndarray:
        logit, _ = self._run(ds)
        return torch.sigmoid(logit).double().cpu().numpy()

    def concept_units(self, ds: Dataset) -> np.ndarray:
        """Concept predictions on the original scale (probabilities for binary, raw values for continuous)."""
        _, u = self._run(ds)
        u = u.cpu().numpy().astype(np.float64)
        s = self.scalers
        return np.where(s.binary, 1.0 / (1.0 + np.exp(-u)), u * s.k_sd + s.k_mu)

    def hidden_units(self, ds: Dataset) -> np.ndarray:
        """What the head reads, before context: concept units (cbm) or trunk features (unconstrained)."""
        _, u = self._run(ds)
        return u.cpu().numpy().astype(np.float64)

    def dependence_check(self, ds: Dataset, seed: int = 0) -> dict[str, float]:
        """AUC of the head with intact inputs vs. with the concept units / the context permuted across rows.
        The head reads only [units, context], so permuting units must collapse a signal-bearing model to ~0.5."""
        y = ds.y
        out = {"auc": auc(y, self.predict(ds))}
        for what in ("units", "context"):
            logit, _ = self._run(ds, perm=what, rng=np.random.default_rng(seed))
            out[f"auc_perm_{what}"] = auc(y, torch.sigmoid(logit).double().cpu().numpy())
        return out


def auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def logloss(y: np.ndarray, p: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _split_fit_val(ds: Dataset, train: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Inner validation = the last `val_frac` of the train rows; fit rows whose label interval reaches the
    validation slice's first t0 are purged (same rule as validation.cv)."""
    train = np.sort(np.asarray(train, dtype=np.int64))
    nv = max(cfg.min_val, int(round(len(train) * cfg.val_frac)))
    if len(train) < 2 * nv:
        raise ValueError(f"train fold too small ({len(train)}) for an inner validation slice of {nv}")
    val, fit = train[-nv:], train[:-nv]
    t0v = ds.meta["t0"].to_numpy()[val].min()
    keep = ds.meta["t1"].to_numpy()[fit] < t0v
    return fit[keep], val


def _train(net: _Net, T_fit, y_fit, w_fit, T_val, y_val, w_val, binary, cfg: Config, seed: int, *, lam: float,
           use_outcome: bool, device: str) -> tuple[int, float]:
    """Train in place; restore the best-validation weights. `use_outcome=False` -> concept loss only (pretraining).
    Early-stopping metric: validation outcome loss (or validation concept loss when use_outcome is False)."""
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(seed)
    n = len(y_fit)
    best, best_state, bad, ran = float("inf"), copy.deepcopy(net.state_dict()), 0, 0

    def outcome(logit, y, w):
        return (F.binary_cross_entropy_with_logits(logit, y, reduction="none") * w).sum() / w.sum()

    for _ in range(cfg.epochs):
        ran += 1
        net.train()
        order = rng.permutation(n)
        for s in range(0, n, cfg.batch_size):
            b = torch.as_tensor(order[s:s + cfg.batch_size], device=device)
            logit, u = net(T_fit["w"][b], T_fit["c"][b])
            loss = torch.zeros((), device=device)
            if use_outcome:
                loss = loss + outcome(logit, y_fit[b], w_fit[b])
            if u is not None and lam > 0:
                loss = loss + lam * _concept_loss(u, T_fit["t"][b], binary)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            logit, u = net(T_val["w"], T_val["c"])
            v = outcome(logit, y_val, w_val).item() if use_outcome else _concept_loss(u, T_val["t"], binary).item()
        if v < best - 1e-6:
            best, best_state, bad = v, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    net.load_state_dict(best_state)
    return ran, best


def _y_w(ds: Dataset, rows: np.ndarray, device: str):
    y = torch.as_tensor(ds.y[rows].astype(np.float32), device=device)
    w = ds.meta["weight"].to_numpy()[rows]
    w = torch.as_tensor((w / max(w.mean(), 1e-12)).astype(np.float32), device=device)
    return y, w


def fit(ds: Dataset, train_rows, *, cfg: Config | None = None, seed: int = 0, device: str = "cpu",
        bottleneck: bool = True, head_hidden: int | None = None, init_state: dict | None = None) -> FittedModel:
    """Fit on `ds.take(train_rows)` only. `ds` may hold test rows; they are never read here."""
    cfg = cfg or Config()
    _seed_all(seed)
    fit_rows, val_rows = _split_fit_val(ds, np.asarray(train_rows), cfg)
    d_fit, d_val = ds.take(fit_rows), ds.take(val_rows)
    sc = _Scalers.fit(d_fit)
    T_fit, T_val = sc.tensors(d_fit, device), sc.tensors(d_val, device)
    y_fit, w_fit = _y_w(ds, fit_rows, device)
    y_val, w_val = _y_w(ds, val_rows, device)
    net = _Net(ds.windows.shape[2], ds.concepts.shape[1], ds.context.shape[1], cfg, bottleneck=bottleneck,
               head_hidden=head_hidden).to(device)
    if init_state is not None:
        net.trunk.load_state_dict(init_state["trunk"])
        if net.readout is not None:
            net.readout.load_state_dict(init_state["readout"])
    binary = torch.as_tensor(sc.binary, device=device)
    ran, best = _train(net, T_fit, y_fit, w_fit, T_val, y_val, w_val, binary, cfg, seed,
                       lam=cfg.lam if bottleneck else 0.0, use_outcome=True, device=device)
    return FittedModel(net, sc, cfg, device, ran, best)


def pretrain_encoder(ds_other: Dataset, *, cfg: Config | None = None, seed: int = 0, device: str = "cpu") -> dict:
    """Concept-only pretraining of trunk + readout on another instrument (PLAN: GBPUSD/USDJPY). Returns weights
    to pass as `init_state=` to `fit` / `fit_predict_oos`. Early-stops on a purged tail slice of `ds_other`.
    Note: scalers are refitted on the target train fold at fine-tune time, so only the weights transfer."""
    cfg = cfg or Config()
    _seed_all(seed)
    fit_rows, val_rows = _split_fit_val(ds_other, np.arange(ds_other.meta.height), cfg)
    d_fit, d_val = ds_other.take(fit_rows), ds_other.take(val_rows)
    sc = _Scalers.fit(d_fit)
    T_fit, T_val = sc.tensors(d_fit, device), sc.tensors(d_val, device)
    net = _Net(ds_other.windows.shape[2], ds_other.concepts.shape[1], ds_other.context.shape[1], cfg).to(device)
    z = torch.zeros(len(fit_rows), device=device)
    zv = torch.zeros(len(val_rows), device=device)
    _train(net, T_fit, z, z + 1, T_val, zv, zv + 1, torch.as_tensor(sc.binary, device=device), cfg, seed,
           lam=1.0, use_outcome=False, device=device)
    return {"trunk": copy.deepcopy(net.trunk.state_dict()), "readout": copy.deepcopy(net.readout.state_dict())}


# ---------------------------------------------------------------------------------------------- OOS driver
@dataclass
class OOSResult:
    frame: pl.DataFrame
    diagnostics: dict[str, Any] = field(default_factory=dict)
    n_params: int = 0
    models: list[FittedModel] = field(default_factory=list)  # last-fold model per seed (for inspection)


def _concept_scores(ds: Dataset, rows: np.ndarray, pred: np.ndarray, binary: np.ndarray) -> dict[str, dict[str, float]]:
    out = {}
    for j, name in enumerate(ds.concept_names):
        t, p = ds.concepts[rows, j].astype(np.float64), pred[:, j]
        m = ~np.isnan(t)
        if m.sum() < 3:
            out[name] = {"metric": "none", "value": None, "corr": None}
            continue
        t, p = t[m], p[m]
        corr = float(np.corrcoef(t, p)[0, 1]) if t.std() > 0 and p.std() > 0 else 0.0
        if binary[j]:
            out[name] = {"metric": "accuracy", "value": float(((p > 0.5) == (t > 0.5)).mean()), "corr": corr}
        else:
            sst = float(((t - t.mean()) ** 2).sum())
            out[name] = {"metric": "r2", "value": float(1 - ((t - p) ** 2).sum() / sst) if sst > 0 else None, "corr": corr}
    return out


def run_oos(ds: Dataset, folds, *, model_name: str, bottleneck: bool, head_hidden: int | None = None,
            config: Config | None = None, seeds=(0,), log_path: Path | os.PathLike | None, device: str = "cpu",
            experiment: str, init_state: dict | None = None) -> OOSResult:
    cfg = config or Config()
    folds = list(folds)
    if not folds:
        raise ValueError("no folds")
    rows_out, models = [], []
    pooled: dict[int, dict[str, list]] = {}
    dep: dict[int, list[dict]] = {}
    nparams = 0
    for seed in seeds:
        pooled[seed] = {"rows": [], "pred": [], "binary": None}
        dep[seed] = []
        for fo in folds:
            m = fit(ds, fo.train, cfg=cfg, seed=int(seed), device=device, bottleneck=bottleneck,
                    head_hidden=head_hidden, init_state=init_state)
            nparams = n_params(m.net)
            test = np.asarray(fo.test, dtype=np.int64)
            d_te = ds.take(test)
            p = m.predict(d_te)
            rows_out.append(pl.DataFrame({
                "candidate_id": d_te.meta["candidate_id"], "known_at": d_te.meta["known_at"],
                "fold": [fo.index] * len(test), "model": [model_name] * len(test), "seed": [int(seed)] * len(test),
                "p": p, "y": d_te.y, "ret_R": d_te.meta["ret_R"]}, schema=OOS_SCHEMA))
            if bottleneck:
                pooled[seed]["rows"].append(test)
                pooled[seed]["pred"].append(m.concept_units(d_te))
                pooled[seed]["binary"] = m.scalers.binary
            dep[seed].append(m.dependence_check(d_te, seed=int(seed)))
        models.append(m)
    frame = pl.concat(rows_out)
    check_oos(frame)
    y, p = frame["y"].to_numpy(), frame["p"].to_numpy()
    diag: dict[str, Any] = {
        "dependence": {str(s): {k: float(np.nanmean([d[k] for d in v])) for k in v[0]} for s, v in dep.items()}}
    if bottleneck:
        diag["concepts"] = {str(s): _concept_scores(ds, np.concatenate(v["rows"]), np.concatenate(v["pred"]), v["binary"])
                            for s, v in pooled.items()}
    metrics = {"oos_logloss": logloss(y, p), "oos_auc": auc(y, p), "n_oos": int(len(y)), "n_folds": len(folds),
               "n_params": nparams, "diagnostics": diag}
    log_trial(experiment, {"model": model_name, "config": dataclasses.asdict(cfg), "seeds": [int(s) for s in seeds],
                           "device": device, "pretrained": init_state is not None},
              folds=[f.index for f in folds], metrics=_json_safe(metrics), log_path=Path(log_path) if log_path else None)
    return OOSResult(frame, diag, nparams, models)


def _json_safe(o):
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def fit_predict_oos(ds: Dataset, folds, *, config: Config | None = None, seeds=(0,), log_path=None,
                    device: str = "cpu", experiment: str = "p4_3/cbm", init_state: dict | None = None) -> pl.DataFrame:
    """OOS frame (model="cbm"); logs ONE trial. Use `cbm_oos` for diagnostics (per-concept accuracy/R2, dependence)."""
    return cbm_oos(ds, folds, config=config, seeds=seeds, log_path=log_path, device=device, experiment=experiment,
                   init_state=init_state).frame


def cbm_oos(ds: Dataset, folds, *, config: Config | None = None, seeds=(0,), log_path=None, device: str = "cpu",
            experiment: str = "p4_3/cbm", init_state: dict | None = None) -> OOSResult:
    return run_oos(ds, folds, model_name="cbm", bottleneck=True, config=config, seeds=seeds, log_path=log_path,
                   device=device, experiment=experiment, init_state=init_state)
