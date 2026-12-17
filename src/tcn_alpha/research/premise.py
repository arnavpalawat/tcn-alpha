"""P2.7 premise test: do causal SMC concept features beat PLACEBO features at predicting triple-barrier
outcomes? (docs/smc-spec.md §10 experiments 1 and 5; research/smc/06 §5.) Decides the concept-bottleneck
premise at Gate 2: if concepts carry no more signal than placebo, the bottleneck starves.

Pure harness: every function takes its data as arguments. Nothing here loads market data; only
`main()` (the real-run entry point, see the bottom) touches the guarded loaders, and it is not run by tests.

Feature matrix (causal)
- Concept features are the suite's per-bar features keyed on `ts_close`. A candidate reads the LAST bar with
  `ts_close <= known_at` (asof backward), never a later row (`asof_index`).
- Context features (session, ATR percentile, spread) are separate, visible columns (spec §8) so the head
  does not need to route them through concept activations.

Placebo (the null) — `placebo_table`
- Default `circular_shift`: the whole concept table is rolled by ONE random offset (>= 10% of the series,
  a multiple of `period` bars so time-of-day alignment is approximately kept). Every column keeps its exact
  marginal distribution, its full autocorrelation (except one seam row) and the cross-column correlation
  between concepts (they move together); only the alignment with price and labels is destroyed.
  Context columns are NOT shifted, so the placebo head still sees real context. That is the right null for
  "do concepts add information beyond what an equally structured, misaligned feature set would?".
- Alternative `block_shuffle`: whole blocks of rows permuted jointly (marginals exact, autocorrelation kept
  inside blocks, destroyed across block edges).
- K independent placebo draws give a permutation-style rank p-value and a mean placebo metric per fold.
- Caveat: concept<->context dependence is broken in the placebo (it is a misaligned concept set, not a
  concept set that stayed consistent with context). Slow trends in a concept can be shared by shifted copies;
  shifts >= 10% of the series and block shuffles limit that, and a trending-concept artefact would favour
  the placebo (conservative for the premise).
"""

from __future__ import annotations

import datetime as dt
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from tcn_alpha.validation import cv, trials

TS = "ts_close"
NY = ZoneInfo("America/New_York")
CONTEXT_COLS = ("ctx_asia", "ctx_london", "ctx_ny", "ctx_atr_pct", "ctx_spread_pips")  # "off" session = baseline
_EXCLUDE_PREFIX = ("sess_", "reg_placebo_")  # sessions are CONTEXT; reg_placebo_* are already placebo levels
_EXCLUDE_SUFFIX = ("_running_high", "_running_low", "_last_high", "_last_low")  # raw price levels, not scale-free
_EXCLUDE = {TS, "spread_flag"}
_US = pl.Datetime("us", "UTC")


def default_concept_cols(features: pl.DataFrame) -> list[str]:
    """Numeric/boolean per-bar suite features that are concepts (scale-free), in frame order."""
    out = []
    for c, t in features.schema.items():
        if c in _EXCLUDE or c.startswith(_EXCLUDE_PREFIX) or c.endswith(_EXCLUDE_SUFFIX):
            continue
        if t.is_numeric() or t == pl.Boolean:
            out.append(c)
    return out


def feature_matrix(features: pl.DataFrame, cols: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """(ts_close as int64 microseconds, n_bars x k float matrix; null/inf -> NaN). Rows must be sorted."""
    ts = features[TS].cast(_US).dt.epoch("us").to_numpy()
    if ts.size > 1 and bool((np.diff(ts) <= 0).any()):
        raise ValueError("features must be strictly increasing in ts_close")
    mat = features.select(pl.col(c).cast(pl.Float64) for c in cols).to_numpy().astype(float, copy=True)
    mat[~np.isfinite(mat)] = np.nan
    return ts, mat


def asof_index(known_at: pl.Series, bar_ts_us: np.ndarray) -> np.ndarray:
    """Row of the last bar with ts_close <= known_at (-1 if none). The ONLY join the harness uses."""
    k = known_at.cast(_US).dt.epoch("us").to_numpy()
    return np.searchsorted(bar_ts_us, k, side="right") - 1


def gather(mat: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Rows of `mat` at `idx`; idx == -1 (no bar yet) gives NaN."""
    out = mat[np.maximum(idx, 0)].copy()
    out[idx < 0] = np.nan
    return out


def _atr(bars: pl.DataFrame, n: int) -> np.ndarray:
    h, l, c = (bars[f"mid_{x}"].to_numpy().astype(float) for x in "hlc")
    prev = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    cs = np.cumsum(np.r_[0.0, tr])
    atr = np.full(len(tr), np.nan)
    if len(tr) >= n:
        atr[n - 1:] = (cs[n:] - cs[:-n]) / n  # trailing mean INCLUDING the bar itself
    return atr


def context_matrix(bars: pl.DataFrame, known_at: pl.Series, *, atr_n: int = 14, pct_window: int = 2000,
                   pip: float = 1e-4) -> np.ndarray:
    """Explicit context at each candidate's known_at (asof bar): session one-hot (NY clock: asia 20-02,
    london 02-08, ny 08-17, else baseline), causal ATR percentile over the trailing `pct_window` bars, spread
    in pips (`spread_c` of that bar). Columns = CONTEXT_COLS."""
    ts = bars[TS].cast(_US).dt.epoch("us").to_numpy()
    idx = asof_index(known_at, ts)
    atr = _atr(bars, atr_n)
    spr = bars["spread_c"].to_numpy().astype(float) / pip
    hour = known_at.cast(_US).dt.convert_time_zone("America/New_York").dt.hour().to_numpy()
    out = np.full((len(idx), len(CONTEXT_COLS)), np.nan)
    out[:, 0] = (hour >= 20) | (hour < 2)
    out[:, 1] = (hour >= 2) & (hour < 8)
    out[:, 2] = (hour >= 8) & (hour < 17)
    for r, i in enumerate(idx):
        if i < 0:
            continue
        w = atr[max(0, i - pct_window + 1): i + 1]
        w = w[np.isfinite(w)]
        if w.size and np.isfinite(atr[i]):
            out[r, 3] = float((w <= atr[i]).mean())
        out[r, 4] = spr[i]
    out[idx < 0, :3] = np.nan
    return out


def placebo_table(mat: np.ndarray, rng: np.random.Generator, *, method: str = "circular_shift", period: int = 1,
                  block: int | None = None, min_shift_frac: float = 0.1) -> np.ndarray:
    """A placebo copy of the per-bar concept table (same shape; see module docstring for why it is fair).

    circular_shift: all columns rolled by one offset in [lo, n - lo], lo >= min_shift_frac * n, a multiple of
    `period` (use bars-per-day to keep time-of-day alignment approximately).
    block_shuffle: full blocks of `block` rows (default 5*period) permuted jointly; the tail stays in place.
    """
    n = mat.shape[0]
    if method == "circular_shift":
        lo = max(period, int(np.ceil(min_shift_frac * n / period)) * period)
        hi = (n - lo) // period
        if lo // period > hi:
            raise ValueError("series too short for the requested shift")
        return np.roll(mat, int(rng.integers(lo // period, hi + 1)) * period, axis=0)
    if method == "block_shuffle":
        b = block or 5 * period
        nb = n // b
        if nb < 3:
            raise ValueError("series too short for block_shuffle")
        perm = rng.permutation(nb)
        if (perm == np.arange(nb)).all():
            perm = np.roll(perm, 1)
        out = mat.copy()
        for dst, src in enumerate(perm):
            out[dst * b:(dst + 1) * b] = mat[src * b:(src + 1) * b]
        return out
    raise ValueError(f"unknown placebo method {method!r}")


def bars_per_day(features: pl.DataFrame) -> int:
    """Median number of bars per UTC day (the natural `period` for placebo_table)."""
    days = features[TS].cast(_US).dt.truncate("1d")
    return max(1, int(features.group_by(days.alias("d")).len()["len"].median()))


# ----------------------------------------------------------------------------- heads and metrics (numpy only)

def log_loss(y: np.ndarray, p: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank AUC with average ranks for ties (Mann-Whitney U); NaN if a class is missing."""
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ss = np.asarray(s)[order]
    ranks = np.empty(len(s))
    starts = np.r_[0, np.flatnonzero(np.diff(ss)) + 1, len(ss)]
    for a, b in zip(starts[:-1], starts[1:]):
        ranks[order[a:b]] = (a + b + 1) / 2.0  # 1-based average rank of the tie block
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _nanmean(a, axis=None):
    """nanmean that is silent (and NaN) on all-NaN slices."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.tanh(0.5 * z))


class Standardizer:
    """Train-fold mean/std; NaN -> 0 (the train mean) after scaling; constant columns become 0."""

    def __init__(self, X: np.ndarray) -> None:
        with np.errstate(all="ignore"):
            self.mu = np.nanmean(X, axis=0)
            sd = np.nanstd(X, axis=0)
        self.mu = np.where(np.isfinite(self.mu), self.mu, 0.0)
        self.sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, np.inf)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        return np.where(np.isfinite(Z), Z, 0.0)


def fit_logistic(Z: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, l2: float = 20.0, iters: int = 60) -> np.ndarray:
    """Weighted L2 logistic regression by Newton steps; returns [intercept, coefs]. Weights are rescaled to mean 1,
    the intercept is unpenalised; the penalty is 0.5 * l2 * ||coef||^2 on the weighted-sum loss."""
    with np.errstate(all="ignore"):  # spurious matmul FP warnings (Accelerate); finiteness is checked by the caller
        return _fit_logistic(Z, y, w, l2, iters)


def _fit_logistic(Z, y, w, l2, iters):
    n, k = Z.shape
    w = np.ones(n) if w is None else np.asarray(w, float) * (n / np.sum(w))
    A = np.c_[np.ones(n), Z]
    pen = np.r_[0.0, np.full(k, l2)]
    beta = np.zeros(k + 1)
    beta[0] = np.log((np.sum(w * y) + 0.5) / (np.sum(w * (1 - y)) + 0.5))
    for _ in range(iters):
        p = _sigmoid(A @ beta)
        g = A.T @ (w * (p - y)) + pen * beta
        H = (A * (w * p * (1 - p))[:, None]).T @ A + np.diag(pen) + 1e-9 * np.eye(k + 1)
        step = np.linalg.solve(H, g)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def fit_ridge(Z: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, l2: float = 20.0) -> np.ndarray:
    """Weighted ridge regression on `y` (e.g. ret_R); returns [intercept, coefs]; intercept unpenalised."""
    n, k = Z.shape
    w = np.ones(n) if w is None else np.asarray(w, float) * (n / np.sum(w))
    A = np.c_[np.ones(n), Z]
    with np.errstate(all="ignore"):
        return _ridge_solve(A, y, w, k, l2)


def _ridge_solve(A, y, w, k, l2):
    H = (A * w[:, None]).T @ A + np.diag(np.r_[0.0, np.full(k, l2)])
    return np.linalg.solve(H + 1e-9 * np.eye(k + 1), (A * w[:, None]).T @ y)


def predict_linear(beta: np.ndarray, Z: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return beta[0] + Z @ beta[1:]


def calibrate_expected_r(p_train: np.ndarray, r_train: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float]:
    """(a, b) of the weighted OLS ret_R ~ a + b * p on TRAIN predictions: maps a win probability to an expected R."""
    beta = fit_ridge(p_train[:, None], r_train, w, l2=0.0)
    return float(beta[0]), float(beta[1])


# ----------------------------------------------------------------------------- walk-forward premise test

METRICS = ("logloss", "auc", "exp_R", "n_sel", "mse")
LOWER_BETTER = {"logloss", "mse"}
PRIMARY = {"logit": "logloss", "ridge": "mse"}


@dataclass(frozen=True)
class PremiseConfig:
    """All knobs; `params()` is the FULL dict written to the trial log."""

    test_span: dt.timedelta = dt.timedelta(days=21)
    embargo: dt.timedelta = dt.timedelta(days=1)  # only bites with include_future=True (cv.py); pure walk-forward purges only
    min_train: int = 200
    include_future: bool = False
    l2: float = 20.0
    heads: tuple[str, ...] = ("logit",)  # "logit" on label==+1, "ridge" on ret_R
    n_placebo: int = 20
    placebo_method: str = "circular_shift"
    placebo_period: int | None = None  # None: median bars per UTC day
    interact_direction: bool = True  # head sees [X, direction * X, direction]; no guessing which concepts are signed
    atr_n: int = 14
    pct_window: int = 2000
    n_boot: int = 2000
    alpha: float = 0.05
    seed: int = 0

    def params(self) -> dict:
        d = asdict(self)
        d["test_span"], d["embargo"] = self.test_span.total_seconds(), self.embargo.total_seconds()
        d["heads"] = list(self.heads)
        return d


def _num(x):
    x = float(x)
    return x if np.isfinite(x) else None


def _clean_candidates(candidates: pl.DataFrame) -> pl.DataFrame:
    need = ["known_at", "direction", "label", "ret_R", "t0", "t1"]
    c = candidates.filter(~pl.col("censored")) if "censored" in candidates.columns else candidates
    return c.drop_nulls(need).sort("known_at", maintain_order=True)


def _hard_cols(mat: np.ndarray, cols: Sequence[str]) -> list[str]:
    """Concepts that are flags/states (<= 3 distinct finite values): the 'hard' bottleneck. Label-free."""
    return [c for j, c in enumerate(cols) if len(np.unique(mat[np.isfinite(mat[:, j]), j])) <= 3]


def _design(Xc: np.ndarray | None, ctx: np.ndarray, d: np.ndarray, interact: bool) -> np.ndarray:
    parts = [ctx, d[:, None]]
    if Xc is not None:
        parts += [Xc, Xc * d[:, None]] if interact else [Xc]
    return np.hstack(parts)


def _fold_weights(events: pl.DataFrame, folds: list[cv.Fold], grid: list[dt.datetime]) -> list[np.ndarray]:
    t0, t1 = events["t0"].to_list(), events["t1"].to_list()
    out = []
    for f in folds:  # uniqueness among TRAIN labels only (AFML 4.4): overlap with test labels is purged anyway
        u = cv.average_uniqueness([t0[i] for i in f.train], [t1[i] for i in f.train], grid)
        out.append(np.asarray(u))
    return out


def _cv_variant(X: np.ndarray, y: np.ndarray, r: np.ndarray, folds: list[cv.Fold], weights: list[np.ndarray], head: str,
                l2: float) -> tuple[dict[str, np.ndarray], list[float]]:
    out = {m: np.full(len(folds), np.nan) for m in METRICS}
    sel_r: list[float] = []
    for k, f in enumerate(folds):
        tr, te, w = np.asarray(f.train), np.asarray(f.test), weights[k]
        st = Standardizer(X[tr])
        Ztr, Zte = st(X[tr]), st(X[te])
        if head == "logit":
            beta = fit_logistic(Ztr, y[tr], w, l2)
            ptr, pte = (_sigmoid(predict_linear(beta, Z)) for Z in (Ztr, Zte))
            a, b = calibrate_expected_r(ptr, r[tr], w)
            er = a + b * pte
            out["logloss"][k], out["auc"][k] = log_loss(y[te], pte), auc(y[te], pte)
        elif head == "ridge":
            er = predict_linear(fit_ridge(Ztr, r[tr], w, l2), Zte)
            out["mse"][k], out["auc"][k] = float(np.mean((r[te] - er) ** 2)), auc(y[te], er)
        else:
            raise ValueError(f"unknown head {head!r}")
        if not (np.isfinite(er).all() and np.isfinite(Zte).all()):
            raise FloatingPointError(f"non-finite out-of-sample prediction in fold {f.index} ({head})")
        sel = er > 0  # the trades a calibrated expected-R rule would take
        out["n_sel"][k] = sel.sum()
        if sel.any():
            out["exp_R"][k] = float(r[te][sel].mean())
            sel_r += r[te][sel].tolist()
    return out, sel_r


def paired_bootstrap(delta: np.ndarray, rng: np.random.Generator, n_boot: int, alpha: float) -> dict:
    """Mean of per-fold paired differences (positive = first arm better) with a percentile CI from resampling FOLDS."""
    d = delta[np.isfinite(delta)]
    if d.size < 2:
        return {"delta": float(d.mean()) if d.size else None, "lo": None, "hi": None, "n_folds": int(d.size)}
    means = d[rng.integers(0, d.size, (n_boot, d.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"delta": float(d.mean()), "lo": float(lo), "hi": float(hi), "n_folds": int(d.size)}


def _oriented(metric: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-fold advantage of arm a over arm b, positive = a better."""
    return (b - a) if metric in LOWER_BETTER else (a - b)


def run_premise_test(candidates: pl.DataFrame, features: pl.DataFrame, bars: pl.DataFrame, *, log_path: Path,
                     config: PremiseConfig | None = None, concept_cols: Sequence[str] | None = None,
                     experiment: str = "premise_test") -> dict:
    """Concepts+context vs placebo+context vs context-only (and hard-concepts+context) under purged walk-forward CV.

    `candidates`: labelled candidates (P2.3 schema + P2.4 labels: known_at, direction, label, ret_R, t0, t1, censored).
    `features`: suite per-bar features (ts_close + columns); `bars`: bars of the same series (context features).
    `log_path` is REQUIRED (no implicit real trial log); every variant x head is logged with `trials.log_trial`.
    Returns a JSON-safe dict (see `premise_verdict` for the Gate-2 summary).
    """
    cfg = config or PremiseConfig()
    ev = _clean_candidates(candidates)
    cols = list(concept_cols or default_concept_cols(features))
    ts, mat = feature_matrix(features, cols)
    period = cfg.placebo_period or bars_per_day(features)
    idx = asof_index(ev["known_at"], ts)
    d = ev["direction"].to_numpy().astype(float)
    y = (ev["label"].to_numpy() == 1).astype(float)
    r = ev["ret_R"].to_numpy().astype(float)
    ctx = context_matrix(bars, ev["known_at"], atr_n=cfg.atr_n, pct_window=cfg.pct_window)
    hard = _hard_cols(mat, cols)
    hj = [cols.index(c) for c in hard]

    X = {"concepts": _design(gather(mat, idx), ctx, d, cfg.interact_direction), "context": _design(None, ctx, d, False)}
    if hard:
        X["concepts_hard"] = _design(gather(mat[:, hj], idx), ctx, d, cfg.interact_direction)
    rng = np.random.default_rng(cfg.seed)
    draws = [_design(gather(placebo_table(mat, rng, method=cfg.placebo_method, period=period), idx), ctx, d,
                     cfg.interact_direction) for _ in range(cfg.n_placebo)]

    folds = list(cv.walk_forward_folds(ev.select("t0", "t1"), test_span=cfg.test_span, embargo=cfg.embargo,
                                       min_train=cfg.min_train, include_future=cfg.include_future))
    if len(folds) < 2:
        raise ValueError(f"only {len(folds)} usable fold(s); need >= 2 for a paired comparison")
    grid = sorted(set(ev["t0"].to_list()) | set(ev["t1"].to_list()))
    weights = _fold_weights(ev, folds, grid)

    res: dict = {
        "n_candidates": ev.height, "base_rate": float(y.mean()), "config": cfg.params(), "concept_cols": cols, "hard_cols": hard,
        "folds": [{"index": f.index, "test_start": f.test_start.isoformat(), "test_end": f.test_end.isoformat(),
                   "n_train": len(f.train), "n_test": len(f.test)} for f in folds],
        "variants": {}, "placebo_draws": {}, "comparisons": {},
    }
    brng = np.random.default_rng(cfg.seed + 1)
    for head in cfg.heads:
        pm_ = PRIMARY[head]
        runs = {name: _cv_variant(x, y, r, folds, weights, head, cfg.l2) for name, x in X.items()}
        pruns = [_cv_variant(x, y, r, folds, weights, head, cfg.l2) for x in draws]
        runs["placebo"] = ({m: _nanmean([p[0][m] for p in pruns], axis=0) for m in METRICS}, pruns[0][1])
        res["placebo_draws"][head] = {m: [_num(_nanmean(p[0][m])) for p in pruns] for m in METRICS}
        for name, (met, sel_r) in runs.items():
            nfeat = (draws[0] if name == "placebo" else X[name]).shape[1]
            means = {m: _num(_nanmean(v)) for m, v in met.items()}
            res["variants"][f"{head}/{name}"] = {"per_fold": {m: [_num(x) for x in v] for m, v in met.items()}, "mean": means,
                                                  "n_features": nfeat}
            trials.log_trial(experiment, {**cfg.params(), "head": head, "variant": name, "n_features": nfeat,
                                          "n_candidates": ev.height, "hard_cols": len(hard), "placebo_draws_averaged": name == "placebo"},
                             folds=[f.index for f in folds], returns=sel_r, metrics={k: v for k, v in means.items() if v is not None},
                             log_path=log_path)
        comp: dict = {}
        for label, a, b in (("concepts_vs_placebo", "concepts", "placebo"), ("concepts_vs_context", "concepts", "context"),
                            ("hard_vs_soft_concepts", "concepts_hard", "concepts")):
            if a not in runs or b not in runs:
                continue
            comp[label] = {m: paired_bootstrap(_oriented(m, runs[a][0][m], runs[b][0][m]), brng, cfg.n_boot, cfg.alpha)
                           for m in (pm_, "auc", "exp_R")}
        # permutation-style rank test: where does the real concept statistic sit among K placebo draws?
        stat = _nanmean(runs["concepts"][0][pm_])
        pstats = np.array([_nanmean(p[0][pm_]) for p in pruns])
        worse_or_equal = (pstats <= stat) if pm_ in LOWER_BETTER else (pstats >= stat)
        comp["concepts_vs_placebo"]["p_rank"] = float((1 + worse_or_equal.sum()) / (len(pstats) + 1))
        res["comparisons"][head] = comp
    return res
