"""Phase 4 shared contract: the Dataset every model reads and the OOS prediction frame every model writes.

P4.1 (dataset.py) builds `Dataset` from labelled candidates + bars + detector-suite features (asof join on
known_at, the premise harness's `asof_index`). P4.2 (gbm.py), P4.3 (cbm.py) and P4.4 consume it and return
`OOS_SCHEMA` frames; P4.5 (ensemble.py, sizing.py) consumes only those frames. Changing anything here is a
contract change: update BRAIN Contracts and message all.

Nothing in Phase 4 may fit on real data before the user decides Gate 2 (d-d3c6); tests use `synthetic_dataset`.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import polars as pl

UTC_US = pl.Datetime("us", "UTC")

# One row per usable labelled candidate, sorted by known_at.
META_SCHEMA = {
    "candidate_id": pl.String,
    "known_at": UTC_US,  # decision time; every feature is computed from data with ts_close <= known_at
    "t0": UTC_US,  # label start (entry bar close)
    "t1": UTC_US,  # label end (exit bar close); purging uses [t0, t1]
    "tf": pl.String,
    "direction": pl.Int8,  # +1 long, -1 short
    "label": pl.Int8,  # +1 TP, -1 SL, 0 time/weekend
    "ret_R": pl.Float64,  # realised net R after costs (labeller of record)
    "weight": pl.Float64,  # sample-uniqueness weight (validation.cv.average_uniqueness)
}

# Out-of-sample predictions: one row per (candidate, model, seed). `p` = P(TP before SL).
OOS_SCHEMA = {
    "candidate_id": pl.String,
    "known_at": UTC_US,
    "fold": pl.Int32,
    "model": pl.String,  # e.g. "logit", "lgbm", "cbm", "unconstrained"
    "seed": pl.Int32,
    "p": pl.Float64,
    "y": pl.Int8,  # 1 if label == +1 else 0
    "ret_R": pl.Float64,
}


@dataclass(frozen=True)
class Dataset:
    meta: pl.DataFrame  # META_SCHEMA
    concepts: np.ndarray  # (n, C) float32: detector concept values at known_at (features AND CBM aux targets)
    context: np.ndarray  # (n, K) float32: minimal context (session, vol regime, spread), premise.CONTEXT_COLS
    windows: np.ndarray  # (n, L, F) float32: scale-free price window ending at the known_at bar (TCN input)
    concept_names: tuple[str, ...]
    context_names: tuple[str, ...]
    window_features: tuple[str, ...]

    def __post_init__(self) -> None:
        n = self.meta.height
        check_frame(self.meta, META_SCHEMA, "meta")
        if self.concepts.shape != (n, len(self.concept_names)):
            raise ValueError(f"concepts {self.concepts.shape} != ({n}, {len(self.concept_names)})")
        if self.context.shape != (n, len(self.context_names)):
            raise ValueError(f"context {self.context.shape} != ({n}, {len(self.context_names)})")
        if self.windows.ndim != 3 or self.windows.shape[0] != n or self.windows.shape[2] != len(self.window_features):
            raise ValueError(f"windows {self.windows.shape} != ({n}, L, {len(self.window_features)})")
        ka = self.meta["known_at"]
        if n > 1 and not ka.is_sorted():
            raise ValueError("meta must be sorted by known_at")

    @property
    def y(self) -> np.ndarray:
        return (self.meta["label"].to_numpy() == 1).astype(np.int8)

    def take(self, rows) -> Dataset:
        rows = np.asarray(rows, dtype=np.int64)
        return Dataset(self.meta[rows], self.concepts[rows], self.context[rows], self.windows[rows],
                       self.concept_names, self.context_names, self.window_features)


def check_frame(df: pl.DataFrame, schema: dict, name: str) -> None:
    missing = [c for c in schema if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing columns {missing}")
    bad = [f"{c}: {df.schema[c]} != {t}" for c, t in schema.items() if df.schema[c] != t]
    if bad:
        raise ValueError(f"{name} dtype mismatch: {bad}")


def check_oos(df: pl.DataFrame) -> None:
    check_frame(df, OOS_SCHEMA, "oos")
    if df.select(pl.struct("candidate_id", "model", "seed").is_duplicated().any()).item():
        raise ValueError("oos has duplicate (candidate_id, model, seed) rows: each candidate is predicted once per model/seed")
    p = df["p"]
    if p.is_null().any() or bool(((p < 0) | (p > 1)).any()):
        raise ValueError("oos p must be in [0, 1] with no nulls")


def synthetic_dataset(n: int = 600, *, n_concepts: int = 8, n_context: int = 5, window: int = 32, n_feat: int = 6,
                      signal: float = 1.0, seed: int = 0, start: dt.datetime | None = None) -> Dataset:
    """A Dataset with a planted, known effect for tests: P(TP) rises with concepts[:, 0] (scaled by `signal`;
    0 = no edge), and the windows' last step carries concepts[:, 0] so a net can recover it.
    Candidates ~6 h apart; each label lasts 2 h, so neighbours never overlap unless n is huge."""
    rng = np.random.default_rng(seed)
    t = (start or dt.datetime(2012, 1, 2, tzinfo=dt.timezone.utc))
    known = [t + dt.timedelta(hours=6 * i) for i in range(n)]
    concepts = rng.normal(size=(n, n_concepts)).astype(np.float32)
    context = rng.normal(size=(n, n_context)).astype(np.float32)
    windows = rng.normal(size=(n, window, n_feat)).astype(np.float32)
    windows[:, -1, 0] = concepts[:, 0]
    p = 1.0 / (1.0 + np.exp(-signal * concepts[:, 0]))
    win = rng.random(n) < p
    label = np.where(win, 1, -1).astype(np.int8)
    rr = 1.5
    ret = np.where(win, rr, -1.0) - 0.05
    meta = pl.DataFrame({
        "candidate_id": [f"syn-{i:06d}" for i in range(n)],
        "known_at": known,
        "t0": [k + dt.timedelta(minutes=5) for k in known],
        "t1": [k + dt.timedelta(hours=2) for k in known],
        "tf": ["M5"] * n,
        "direction": rng.choice([-1, 1], n).astype(np.int8),
        "label": label,
        "ret_R": ret.astype(float),
        "weight": np.ones(n),
    }, schema=META_SCHEMA)
    return Dataset(meta, concepts, context, windows,
                   tuple(f"c{i}" for i in range(n_concepts)), tuple(f"x{i}" for i in range(n_context)),
                   tuple(f"w{i}" for i in range(n_feat)))
