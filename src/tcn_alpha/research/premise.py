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

Placebo (the null) — `placebo_candidate_block` (default, "candidate_roll") and the legacy table methods
- Candidates are EVENT-CONDITIONED (setup rows). A placebo that rolls the whole per-bar table by a random offset
  lands the candidate rows on arbitrary non-event bars, so the placebo concept values come from a different
  distribution than the real ones (setup-defining flags vs ordinary bars). That biases the null in both directions
  (measured: mode A 8/8 false passes, mode B 7/8 false fails). Legacy `circular_shift` / `block_shuffle` are kept
  only as diagnostics; `rule1_pass` is False unless the placebo is `candidate_roll`.
- `candidate_roll`: the concept block AT THE CANDIDATE ROWS is rolled circularly among candidates by one random
  offset (>= 10% of the stratum), WITHIN strata of (direction, session). Every concept column keeps its exact
  candidate-conditional marginal, its autocorrelation along the candidate sequence, the cross-column
  correlation, and its dependence on direction and session; only its alignment with the label is destroyed.
  Context, direction, label and weights stay aligned. Same event machinery, so a no-edge world is a true null.
- K independent draws; every draw is its own logged trial (`run_premise_test`).

Rule 1 (d-d3c6 / d-0c31): deflated significance
- Per candidate and arm the out-of-sample loss is kept (logloss for the logit head, squared error for ridge).
  Each arm's trial series is x_a = weekly SUM of (L_placebo_ref - L_a): positive = better than the placebo. The
  reference is the mean over placebo draws (leave-one-out for a draw's own series so draw and concept series have
  comparable variance). Weekly bins remove most of the overlap/serial dependence between candidates.
- Deflated Sharpe (Bailey & Lopez de Prado 2014): DSR = PSR(SR0), SR0 = expected_max_sharpe(N, V), N = EVERY trial
  logged by this run (all heads x (variants + each placebo draw)) plus `prior_trials`, V = cross-trial variance of
  the weekly-differential Sharpe ratios of the placebo draws (the null trials; unaffected by a real effect).
  A head passes if DSR >= 1 - alpha. `rule1_pass` needs EVERY head to pass. Chosen over a permutation test because
  K >= 499 refits of ~1000 columns x ~100 folds is infeasible, and because DSR is what d-d3c6 names and what the
  other Phase 2 rules use. The fold-bootstrap CI and the rank p are reported as diagnostics only.
- "Beats placebo" (rule 1) and "adds over context-only" are reported separately.
- 2013 era split by fold `test_start`: per-era effect, CI and sign agreement (reported; same sign is rule 5).
"""

from __future__ import annotations

import datetime as dt
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from tcn_alpha.validation import cv, stats, trials

TS = "ts_close"
NY = ZoneInfo("America/New_York")
CONTEXT_COLS = ("ctx_asia", "ctx_london", "ctx_ny", "ctx_atr_pct", "ctx_spread_pips")  # "off" session = baseline
_EXCLUDE_PREFIX = ("sess_", "reg_placebo_")  # sessions are CONTEXT; reg_placebo_* are already placebo levels
_EXCLUDE_SUFFIX = ("_running_high", "_running_low", "_last_high", "_last_low")  # raw price levels, not scale-free
_EXCLUDE = {TS, "spread_flag"}
_US = pl.Datetime("us", "UTC")
ERA_CUT = dt.datetime(2013, 1, 1, tzinfo=dt.timezone.utc)  # d-0c31: data-era break, split by fold test_start
_WEEK_US = 7 * 86_400 * 1_000_000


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


def placebo_candidate_block(Xc: np.ndarray, strata: np.ndarray, rng: np.random.Generator, *, min_shift_frac: float = 0.1) -> np.ndarray:
    """Placebo concept block for the CANDIDATE rows (rows of `Xc` = candidates in time order): within each stratum the
    rows are rolled circularly by one random offset (>= `min_shift_frac` of the stratum; half of it if too small), so
    each candidate gets the concept values of another candidate of the same (direction, session). Marginals, column
    correlations and autocorrelation along the candidate sequence are exact; only the label alignment is destroyed."""
    out = Xc.copy()
    for s_ in np.unique(strata):
        idx = np.flatnonzero(strata == s_)
        m = idx.size
        if m < 2:
            continue
        lo = max(1, int(np.ceil(min_shift_frac * m)))
        shift = int(rng.integers(lo, m - lo + 1)) if m - lo >= lo else max(1, m // 2)
        out[idx] = np.roll(Xc[idx], shift, axis=0)
    return out


def _strata(ctx: np.ndarray, d: np.ndarray) -> np.ndarray:
    """(direction, session) stratum id per candidate; session = argmax of the one-hot ctx columns, 3 = baseline/unknown."""
    sess = np.where(np.isnan(ctx[:, :3]).any(axis=1), 3, np.where(ctx[:, :3].sum(axis=1) > 0, np.argmax(ctx[:, :3], axis=1), 3))
    return (d > 0).astype(int) * 4 + sess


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
    l2: float | None = None  # None: prior-based `default_l2` (pre-registered, NOT tuned); a number fixes l2 for every variant
    ridge_rho: float = 0.05  # prior: the whole feature block explains <= this share of var(ret_R) -> l2 = var(r) * k / rho
    logit_rho: float = 0.25  # prior: the linear predictor has variance <= this (logit units^2) -> l2 = k / rho
    heads: tuple[str, ...] = ("logit",)  # "logit" on label==+1, "ridge" on ret_R
    n_placebo: int = 30
    placebo_method: str = "candidate_roll"  # "circular_shift" / "block_shuffle" = legacy table-level (biased for event-conditioned candidates)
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


def default_l2(head: str, k: int, r_train: np.ndarray, cfg: PremiseConfig) -> float:
    """Pre-registered ridge strength from a prior, not from dev-data tuning. With standardized columns, a coefficient prior
    variance tau^2 = rho / k bounds the explained variance of the whole block by rho; l2 = noise_var / tau^2.
    ridge: noise_var = var(ret_R), rho = ridge_rho (0.05) -> l2 = 20 * k * var(r). logit: l2 = k / logit_rho (= 4k).
    The same k gives the same l2 for concepts and every placebo draw, so the comparison stays like-for-like."""
    if cfg.l2 is not None:
        return float(cfg.l2)
    if head == "ridge":
        return float(np.var(r_train)) * k / cfg.ridge_rho
    return k / cfg.logit_rho


def _num(x):
    x = float(x)
    return x if np.isfinite(x) else None


def _clean_candidates(candidates: pl.DataFrame) -> pl.DataFrame:
    need = ["known_at", "direction", "label", "ret_R", "t0", "t1"]
    c = candidates.filter(~pl.col("censored")) if "censored" in candidates.columns else candidates
    if "exit_reason" in c.columns:  # entry_beyond_barrier has no realized trade (null ret_R); "weekend" exits are valid trades: kept
        c = c.filter(pl.col("exit_reason").is_null() | (pl.col("exit_reason") != "entry_beyond_barrier"))
    return c.drop_nulls(need).sort("known_at", maintain_order=True)  # also drops any row with a null ret_R / label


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
                cfg: PremiseConfig) -> tuple[dict[str, np.ndarray], list[float], np.ndarray, list[float]]:
    """-> (per-fold metrics, selected-trade R, per-candidate OOS loss over the concatenated fold test rows, l2 used per fold)."""
    out = {m: np.full(len(folds), np.nan) for m in METRICS}
    sel_r: list[float] = []
    losses: list[np.ndarray] = []
    l2s: list[float] = []
    for k, f in enumerate(folds):
        tr, te, w = np.asarray(f.train), np.asarray(f.test), weights[k]
        st = Standardizer(X[tr])
        Ztr, Zte = st(X[tr]), st(X[te])
        l2 = default_l2(head, Ztr.shape[1], r[tr], cfg)
        l2s.append(l2)
        if head == "logit":
            beta = fit_logistic(Ztr, y[tr], w, l2)
            ptr, pte = (_sigmoid(predict_linear(beta, Z)) for Z in (Ztr, Zte))
            a, b = calibrate_expected_r(ptr, r[tr], w)
            er = a + b * pte
            out["logloss"][k], out["auc"][k] = log_loss(y[te], pte), auc(y[te], pte)
            pc = np.clip(pte, 1e-12, 1 - 1e-12)
            losses.append(-(y[te] * np.log(pc) + (1 - y[te]) * np.log(1 - pc)))
        elif head == "ridge":
            er = predict_linear(fit_ridge(Ztr, r[tr], w, l2), Zte)
            out["mse"][k], out["auc"][k] = float(np.mean((r[te] - er) ** 2)), auc(y[te], er)
            losses.append((r[te] - er) ** 2)
        else:
            raise ValueError(f"unknown head {head!r}")
        if not (np.isfinite(er).all() and np.isfinite(Zte).all()):
            raise FloatingPointError(f"non-finite out-of-sample prediction in fold {f.index} ({head})")
        sel = er > 0  # the trades a calibrated expected-R rule would take
        out["n_sel"][k] = sel.sum()
        if sel.any():
            out["exp_R"][k] = float(r[te][sel].mean())
            sel_r += r[te][sel].tolist()
    return out, sel_r, np.concatenate(losses), l2s


def cluster_bootstrap(values: np.ndarray, clusters: np.ndarray, rng: np.random.Generator, n_boot: int, alpha: float) -> dict:
    """Mean of `values` with a percentile CI from resampling whole CLUSTERS (e.g. weeks) with replacement (ratio estimator:
    total / count of the resampled clusters). Units inside a cluster share time and placebo bars, so they are not independent."""
    ok = np.isfinite(values)
    v, c = values[ok], clusters[ok]
    if v.size == 0:
        return {"delta": None, "lo": None, "hi": None, "n_folds": 0, "n_clusters": 0}
    _, inv = np.unique(c, return_inverse=True)
    tot, cnt = np.bincount(inv, weights=v), np.bincount(inv).astype(float)
    out = {"delta": float(v.mean()), "lo": None, "hi": None, "n_folds": int(v.size), "n_clusters": int(tot.size)}
    if tot.size < 2:
        return out
    pick = rng.integers(0, tot.size, (n_boot, tot.size))
    means = tot[pick].sum(axis=1) / cnt[pick].sum(axis=1)
    out["lo"], out["hi"] = (float(q) for q in np.quantile(means, [alpha / 2, 1 - alpha / 2]))
    return out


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


@dataclass(frozen=True)
class EraEffect:
    delta: float | None
    lo: float | None
    hi: float | None
    n_folds: int


@dataclass(frozen=True)
class HeadStats:
    """Per-head rule-1 statistics. Positive deltas = concepts better (logloss/mse: placebo minus concepts)."""

    head: str
    metric: str
    delta: float | None  # concepts vs mean placebo, fold means
    ci_lo: float | None  # fold-bootstrap CI (diagnostic, NOT deflated)
    ci_hi: float | None
    auc_delta: float | None
    auc_lo: float | None
    auc_hi: float | None
    p_rank: float
    sr_weekly: float | None  # Sharpe of the weekly-summed per-candidate loss differential (concepts vs placebo)
    n_weeks: int
    sr_variance_null: float | None  # cross-trial variance of placebo-draw weekly Sharpe ratios
    sr0: float | None  # expected max Sharpe over n_trials null trials
    n_trials: int  # honest N used for the deflation
    dsr: float | None
    beats_placebo: bool  # dsr >= 1 - alpha
    adds_over_context: bool  # concepts vs context-only fold CI strictly above 0 (reported separately, S4)
    delta_vs_context: float | None
    context_lo: float | None
    context_hi: float | None
    era: dict = field(default_factory=dict)  # {"pre": EraEffect, "post": EraEffect} as dicts
    era_same_sign: bool | None = None


@dataclass(frozen=True)
class Rule1Result:
    heads: tuple[HeadStats, ...]
    n_trials: int  # this run's logged trials + prior_trials
    n_trials_run: int
    prior_trials: int
    alpha: float
    placebo_method: str
    rule1_pass: bool  # EVERY head beats the placebo after deflation (and the placebo is the event-matched one)
    adds_over_context_all: bool
    era_same_sign_all: bool | None
    reasons: tuple[str, ...]


def _weekly(x: np.ndarray, wk: np.ndarray) -> np.ndarray:
    """Sums of the per-candidate series `x` within each (non-empty) week bin `wk` (int)."""
    _, inv = np.unique(wk, return_inverse=True)
    return np.bincount(inv, weights=x)


def _sr(x: np.ndarray) -> float:
    return stats.sharpe(x) if x.size >= 2 else float("nan")


def _era_effect(delta: np.ndarray, mask: np.ndarray, rng: np.random.Generator, cfg: PremiseConfig) -> EraEffect:
    b = paired_bootstrap(delta[mask], rng, cfg.n_boot, cfg.alpha)
    return EraEffect(b["delta"], b["lo"], b["hi"], b["n_folds"])


def run_premise_test(candidates: pl.DataFrame, features: pl.DataFrame, bars: pl.DataFrame, *, log_path: Path,
                     config: PremiseConfig | None = None, concept_cols: Sequence[str] | None = None,
                     experiment: str = "premise_test", prior_trials: int = 0) -> dict:
    """Concepts+context vs placebo+context vs context-only (and hard-concepts+context) under purged walk-forward CV.

    `candidates`: labelled candidates (P2.3 schema + P2.4 labels: known_at, direction, label, ret_R, t0, t1, censored).
    `features`: suite per-bar features (ts_close + columns); `bars`: bars of the same series (context features).
    `log_path` is REQUIRED (no implicit real trial log). Every variant x head AND every placebo draw is logged as its
    own trial; the honest N = trials this run added to the log (`count_trials` delta, so pass a log you control)
    + `prior_trials` (trials of other Phase 2 experiments the caller wants deflated over).
    Returns a JSON-safe dict; `result["rule1"]` is `asdict(Rule1Result)` (see `premise_verdict` for the summary).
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
    Xc = gather(mat, idx)
    strata = _strata(ctx, d)

    X = {"concepts": _design(Xc, ctx, d, cfg.interact_direction), "context": _design(None, ctx, d, False)}
    if hard:
        X["concepts_hard"] = _design(gather(mat[:, hj], idx), ctx, d, cfg.interact_direction)

    def draw_design(k: int) -> np.ndarray:  # lazy: one design in memory at a time
        rng_k = np.random.default_rng([cfg.seed, k])
        if cfg.placebo_method == "candidate_roll":
            xc = placebo_candidate_block(Xc, strata, rng_k)
        else:  # legacy table-level placebo: biased for event-conditioned candidates
            xc = gather(placebo_table(mat, rng_k, method=cfg.placebo_method, period=period), idx)
        return _design(xc, ctx, d, cfg.interact_direction)

    folds = list(cv.walk_forward_folds(ev.select("t0", "t1"), test_span=cfg.test_span, embargo=cfg.embargo,
                                       min_train=cfg.min_train, include_future=cfg.include_future))
    if len(folds) < 2:
        raise ValueError(f"only {len(folds)} usable fold(s); need >= 2 for a paired comparison")
    if cfg.n_placebo < 2:
        raise ValueError("n_placebo must be >= 2 (leave-one-out placebo reference and null Sharpe variance)")
    grid = sorted(set(ev["t0"].to_list()) | set(ev["t1"].to_list()))
    weights = _fold_weights(ev, folds, grid)
    test_rows = np.concatenate([np.asarray(f.test) for f in folds])
    wk = (ev["known_at"].cast(_US).dt.epoch("us").to_numpy()[test_rows] // _WEEK_US).astype(np.int64)
    era_post = np.array([f.test_start >= ERA_CUT for f in folds])

    res: dict = {
        "n_candidates": ev.height, "base_rate": float(y.mean()), "config": cfg.params(), "concept_cols": cols, "hard_cols": hard,
        "folds": [{"index": f.index, "test_start": f.test_start.isoformat(), "test_end": f.test_end.isoformat(),
                   "n_train": len(f.train), "n_test": len(f.test)} for f in folds],
        "variants": {}, "placebo_draws": {}, "comparisons": {},
    }
    n_before = trials.count_trials(log_path=log_path)
    n_logged = 0
    brng = np.random.default_rng(cfg.seed + 1)
    per_head: dict = {}
    fold_ids = [f.index for f in folds]

    def log(head, name, nfeat, extra, weekly, means):
        nonlocal n_logged
        trials.log_trial(experiment, {**cfg.params(), "head": head, "variant": name, "n_features": nfeat, "n_candidates": ev.height,
                                      "hard_cols": len(hard), **extra},
                         folds=fold_ids, returns=weekly.tolist(), metrics={k: v for k, v in means.items() if v is not None},
                         log_path=log_path)
        n_logged += 1

    for head in cfg.heads:
        pm_ = PRIMARY[head]
        runs = {name: _cv_variant(x, y, r, folds, weights, head, cfg) for name, x in X.items()}
        pruns = []
        for k in range(cfg.n_placebo):
            pruns.append(_cv_variant(draw_design(k), y, r, folds, weights, head, cfg))
        nfeat_p = draw_design(0).shape[1]
        Lp = np.stack([p[2] for p in pruns])  # (K, n_test_rows)
        Lbar = Lp.mean(axis=0)
        K = cfg.n_placebo
        runs["placebo"] = ({m: _nanmean([p[0][m] for p in pruns], axis=0) for m in METRICS}, [], Lbar, pruns[0][3])
        res["placebo_draws"][head] = {m: [_num(_nanmean(p[0][m])) for p in pruns] for m in METRICS}
        # trial series: weekly sum of (placebo reference loss - arm loss); positive = better than placebo
        wk_arm = {name: _weekly(Lbar - runs[name][2], wk) for name in runs if name != "placebo"}
        wk_draw = [_weekly((Lp.sum(axis=0) - Lp[k]) / (K - 1) - Lp[k], wk) for k in range(K)]
        for name, (met, _sel, _loss, l2s) in runs.items():
            nfeat = nfeat_p if name == "placebo" else X[name].shape[1]
            means = {m: _num(_nanmean(v)) for m, v in met.items()}
            res["variants"][f"{head}/{name}"] = {"per_fold": {m: [_num(x) for x in v] for m, v in met.items()}, "mean": means,
                                                  "n_features": nfeat, "l2": _num(np.mean(l2s))}
            if name != "placebo":  # "placebo" is the mean of the draws below, not a trial of its own
                log(head, name, nfeat, {"l2_used": float(np.mean(l2s))}, wk_arm[name], means)
        for k, p in enumerate(pruns):
            log(head, "placebo_draw", nfeat_p, {"draw": k}, wk_draw[k], {m: _num(_nanmean(v)) for m, v in p[0].items()})
        comp: dict = {}
        for label, a_, b_ in (("concepts_vs_placebo", "concepts", "placebo"), ("concepts_vs_context", "concepts", "context"),
                              ("hard_vs_soft_concepts", "concepts_hard", "concepts")):
            if a_ not in runs or b_ not in runs:
                continue
            comp[label] = {m: paired_bootstrap(_oriented(m, runs[a_][0][m], runs[b_][0][m]), brng, cfg.n_boot, cfg.alpha)
                           for m in (pm_, "auc", "exp_R")}
        stat = _nanmean(runs["concepts"][0][pm_])  # rank of the real statistic among the K placebo draws (diagnostic)
        pstats = np.array([_nanmean(p[0][pm_]) for p in pruns])
        worse_or_equal = (pstats <= stat) if pm_ in LOWER_BETTER else (pstats >= stat)
        comp["concepts_vs_placebo"]["p_rank"] = float((1 + worse_or_equal.sum()) / (len(pstats) + 1))
        res["comparisons"][head] = comp
        per_head[head] = (runs, wk_arm["concepts"], wk_draw)

    n_run = max(trials.count_trials(log_path=log_path) - n_before, n_logged)
    n_trials = n_run + int(prior_trials)
    heads_out = []
    for head in cfg.heads:
        pm_ = PRIMARY[head]
        runs, x_c, x_draws = per_head[head]
        comp = res["comparisons"][head]
        vp, vc = comp["concepts_vs_placebo"], comp["concepts_vs_context"]
        delta_f = _oriented(pm_, runs["concepts"][0][pm_], runs["placebo"][0][pm_])
        eras = {"pre": _era_effect(delta_f, ~era_post, brng, cfg), "post": _era_effect(delta_f, era_post, brng, cfg)}
        same = None
        if eras["pre"].delta is not None and eras["post"].delta is not None:
            same = bool(np.sign(eras["pre"].delta) == np.sign(eras["post"].delta) != 0)
        v = float(np.nanvar([_sr(x) for x in x_draws], ddof=1)) if cfg.n_placebo >= 3 else float("nan")
        sr = _sr(x_c)
        sr0 = stats.expected_max_sharpe(n_trials, v) if np.isfinite(v) else float("nan")
        dsr = stats.probabilistic_sharpe_ratio(x_c, sr0) if np.isfinite(sr) and np.isfinite(sr0) else float("nan")
        beats = bool(np.isfinite(dsr) and dsr >= 1 - cfg.alpha)
        heads_out.append(HeadStats(
            head, pm_, vp[pm_]["delta"], vp[pm_]["lo"], vp[pm_]["hi"], vp["auc"]["delta"], vp["auc"]["lo"], vp["auc"]["hi"], vp["p_rank"],
            _num(sr), int(x_c.size), _num(v), _num(sr0), n_trials, _num(dsr), beats, _excl_zero(vc[pm_]) > 0, vc[pm_]["delta"],
            vc[pm_]["lo"], vc[pm_]["hi"], {k: asdict(e) for k, e in eras.items()}, same))
    reasons = [f"{h.head}: DSR {h.dsr if h.dsr is None else round(h.dsr, 4)} < {1 - cfg.alpha}" for h in heads_out if not h.beats_placebo]
    legacy = cfg.placebo_method != "candidate_roll"
    if legacy:
        reasons.append(f"placebo_method {cfg.placebo_method!r} is table-level (biased for event-conditioned candidates); rule 1 not credited")
    signs = [h.era_same_sign for h in heads_out]
    r1 = Rule1Result(tuple(heads_out), n_trials, n_run, int(prior_trials), cfg.alpha, cfg.placebo_method,
                     bool(all(h.beats_placebo for h in heads_out) and not legacy), bool(all(h.adds_over_context for h in heads_out)),
                     None if any(x is None for x in signs) else bool(all(signs)), tuple(reasons))
    res["rule1"] = asdict(r1)
    return res


# ----------------------------------------------------------------------------- FVG / OB vs matched random zones (spec §10 exp 5)

@dataclass(frozen=True)
class ZoneConfig:
    """Explicit rules of the zone-reaction target (research/smc/03 §15: state horizon, barriers, ties, censoring)."""

    max_wait_bars: int = 48  # the limit order rests this many bars after known_at; unfilled -> not filled (reported)
    horizon_bars: int = 48  # bars held after the fill bar (the fill bar is bar 0); then exit at the executable close
    rr: float = 1.0  # target = rr * (entry - stop)
    buffer_pips: float = 0.5  # stop sits this far beyond the distal edge
    cost_pips: float = 0.0  # EXTRA round-turn commission/slippage; the spread is already in the bid/ask prices
    n_match: int = 5  # placebo zones per real zone
    match_window: dt.timedelta = dt.timedelta(days=7)  # placebo bar within +- this of the real zone's known_at
    atr_n: int = 14
    pip: float = 1e-4
    n_boot: int = 2000
    alpha: float = 0.05
    seed: int = 0


_BAR_COLS = ("bid_o", "bid_h", "bid_l", "bid_c", "ask_o", "ask_h", "ask_l", "ask_c", "mid_c")


def evaluate_zone(a: dict[str, np.ndarray], i0: int, direction: int, top: float, bottom: float, cfg: ZoneConfig) -> tuple[bool, bool, bool, float]:
    """One resting limit order at the zone's proximal edge, decided at bar i0 (orders act from i0+1).
    -> (filled, resolved, hit_tp, ret_R). Long: buy limit at `top`, fills when ASK low <= top (at min(top, ask open)),
    stop = bottom - buffer, exits on the BID side. Short mirrors on the other side (fill on BID high, exits on ASK).
    Barriers: stop first when stop and target share a bar; the target is not credited on the fill bar (intra-bar order
    unknown), the stop is; a gap through a barrier exits at the open. Unresolved = vertical barrier past the data end.
    ret_R = (exit - fill - cost) / (fill - stop), signed for direction."""
    n = len(a["mid_c"])
    buf, long_ = cfg.buffer_pips * cfg.pip, direction > 0
    if long_:
        edge, stop = top, bottom - buf
        tp = edge + cfg.rr * (edge - stop)
        enter, ex_lo, ex_hi, ex_o, ex_c = a["ask_l"], a["bid_l"], a["bid_h"], a["bid_o"], a["bid_c"]
    else:
        edge, stop = bottom, top + buf
        tp = edge - cfg.rr * (stop - edge)
        enter, ex_lo, ex_hi, ex_o, ex_c = a["bid_h"], a["ask_h"], a["ask_l"], a["ask_o"], a["ask_c"]
    s = i0 + 1
    if s >= n:
        return False, False, False, float("nan")
    w = enter[s: s + cfg.max_wait_bars]
    touch = (w <= edge) if long_ else (w >= edge)
    if not touch.any():
        return False, False, False, float("nan")
    j = s + int(np.argmax(touch))
    fill = min(edge, a["ask_o"][j]) if long_ else max(edge, a["bid_o"][j])
    risk = (fill - stop) if long_ else (stop - fill)
    if risk <= 0:
        return True, False, False, float("nan")
    end = min(j + cfg.horizon_bars, n - 1)
    seg = slice(j, end + 1)
    stop_hit = (ex_lo[seg] <= stop) if long_ else (ex_lo[seg] >= stop)  # long: bid low <= stop; short: ask high >= stop
    tp_hit = (ex_hi[seg] >= tp) if long_ else (ex_hi[seg] <= tp)
    tp_hit[0] = False  # no target credit on the fill bar
    sb = int(np.argmax(stop_hit)) if stop_hit.any() else None
    tb = int(np.argmax(tp_hit)) if tp_hit.any() else None
    sign = 1.0 if long_ else -1.0
    if sb is not None and (tb is None or sb <= tb):
        o = ex_o[j + sb]
        exit_px = min(stop, o) if long_ else max(stop, o)
        hit = False
    elif tb is not None:
        o = ex_o[j + tb]
        exit_px = max(tp, o) if long_ else min(tp, o)
        hit = True
    elif j + cfg.horizon_bars <= n - 1:
        exit_px, hit = ex_c[j + cfg.horizon_bars], False
    else:
        return True, False, False, float("nan")  # censored by the end of the data
    return True, True, hit, float((sign * (exit_px - fill) - cfg.cost_pips * cfg.pip) / risk)


def _ny_bin(ts: pl.Series) -> np.ndarray:
    h = ts.cast(_US).dt.convert_time_zone("America/New_York").dt.hour().to_numpy()
    return np.select([(h >= 20) | (h < 2), (h >= 2) & (h < 8), (h >= 8) & (h < 17)], [0, 1, 2], 3)


def placebo_zone(direction: int, height: float, distance: float, price: float) -> tuple[float, float]:
    """(top, bottom) of a random zone with the real zone's height, direction and signed distance from `price`
    (long: zone below price, distance = price - top; short: zone above, distance = bottom - price)."""
    if direction > 0:
        top = price - distance
        return top, top - height
    bottom = price + distance
    return bottom + height, bottom


def zones_from_events(events: pl.DataFrame, kinds: Sequence[str] = ("fvg", "order_block")) -> pl.DataFrame:
    """Zone table (zone_id, kind, known_at, direction, top, bottom) from suite events; known_at is the only time used."""
    z = events.filter(pl.col("type").is_in(list(kinds)) & pl.col("top").is_not_null() & (pl.col("direction") != 0))
    return z.select(zone_id="event_id", kind="type", known_at="known_at", direction="direction", top="top", bottom="bottom")


def zone_vs_random(zones: pl.DataFrame, bars: pl.DataFrame, *, config: ZoneConfig | None = None) -> dict:
    """Real zones vs placebo zones matched on height, direction, distance from the decision-bar mid, session and
    time (+- `match_window`) and on ATR (the closest-ATR 4*n_match eligible bars, then n_match drawn at random),
    evaluated with identical rules (`evaluate_zone`). Placebo bars exclude every real zone's decision bar.
    Result: pooled real/placebo fill, hit and mean net R, and per-zone paired differences (real - placebo) with
    WEEK-CLUSTER bootstrap CIs (zones overlap in time and share placebo bars within +-match_window), for all kinds and per kind."""
    cfg = config or ZoneConfig()
    a = {c: bars[c].to_numpy().astype(float) for c in _BAR_COLS}
    ts = bars[TS].cast(_US).dt.epoch("us").to_numpy()
    atr = _atr(bars, cfg.atr_n)
    sbin = _ny_bin(bars[TS])
    z = zones.sort("known_at", maintain_order=True)
    i0s = asof_index(z["known_at"], ts)
    ok = (i0s >= 0) & (i0s < len(ts) - 1)
    forbidden = np.zeros(len(ts), bool)
    forbidden[i0s[ok]] = True
    win = int(cfg.match_window.total_seconds() * 1e6)
    kinds, dirs = z["kind"].to_list(), z["direction"].to_numpy()
    tops, bots = z["top"].to_numpy().astype(float), z["bottom"].to_numpy().astype(float)
    rows = []
    for zi, i0 in enumerate(i0s):
        if not ok[zi] or not np.isfinite(atr[i0]):
            continue
        d = int(dirs[zi])
        h = tops[zi] - bots[zi]
        dist = (a["mid_c"][i0] - tops[zi]) if d > 0 else (bots[zi] - a["mid_c"][i0])
        pool = np.flatnonzero((np.abs(ts - ts[i0]) <= win) & (sbin == sbin[i0]) & ~forbidden & np.isfinite(atr))
        pool = pool[pool < len(ts) - 1]
        real = evaluate_zone(a, int(i0), d, tops[zi], bots[zi], cfg)
        if pool.size == 0:
            rows.append((kinds[zi], real, [], int(ts[i0] // _WEEK_US)))
            continue
        rng = np.random.default_rng([cfg.seed, zi])
        near = pool[np.argsort(np.abs(atr[pool] - atr[i0]), kind="stable")[: cfg.n_match * 4]]
        pick = rng.choice(near, size=cfg.n_match, replace=near.size < cfg.n_match)
        outs = [evaluate_zone(a, int(p), d, *placebo_zone(d, h, dist, a["mid_c"][p]), cfg) for p in pick]
        rows.append((kinds[zi], real, outs, int(ts[i0] // _WEEK_US)))
    brng = np.random.default_rng(cfg.seed + 1)
    res = {"config": {"max_wait_bars": cfg.max_wait_bars, "horizon_bars": cfg.horizon_bars, "rr": cfg.rr, "buffer_pips": cfg.buffer_pips,
                      "cost_pips": cfg.cost_pips, "n_match": cfg.n_match, "seed": cfg.seed},
           "n_zones": z.height, "n_evaluated": len(rows)}
    for name in ("all", *sorted(set(kinds))):
        sel = [r for r in rows if name == "all" or r[0] == name]
        res[name] = _zone_summary(sel, brng, cfg)
    return res


def _zone_summary(rows: list, rng: np.random.Generator, cfg: ZoneConfig) -> dict:
    def pooled(outs: list) -> dict:
        o = np.array(outs, float).reshape(-1, 4)
        fill, res_, hit, r = o[:, 0] > 0, o[:, 1] > 0, o[:, 2] > 0, o[:, 3]
        return {"n": int(len(o)), "fill_rate": _num(fill.mean()) if len(o) else None, "n_resolved": int(res_.sum()),
                "hit_rate": _num(hit[res_].mean()) if res_.any() else None, "mean_R": _num(r[res_].mean()) if res_.any() else None}

    real = pooled([r[1] for r in rows])
    plc = pooled([o for r in rows for o in r[2]])
    d_fill, d_hit, d_r, w_fill, w_res = [], [], [], [], []
    for _, re, ps, wk in rows:
        pr = [p for p in ps if p[1]]
        d_fill.append(float(re[0]) - float(np.mean([p[0] for p in ps])) if ps else np.nan)
        w_fill.append(wk)
        if re[1] and pr:
            d_hit.append(float(re[2]) - float(np.mean([p[2] for p in pr])))
            d_r.append(re[3] - float(np.mean([p[3] for p in pr])))
            w_res.append(wk)
    boot = lambda x, w: cluster_bootstrap(np.array(x, float), np.array(w, np.int64), rng, cfg.n_boot, cfg.alpha)  # noqa: E731
    return {"real": real, "placebo": plc, "paired": {"fill_rate": boot(d_fill, w_fill), "hit_rate": boot(d_hit, w_res), "mean_R": boot(d_r, w_res)}}


# ----------------------------------------------------------------------------- Gate 2 verdict, report, real-run entry point

CAVEATS = (
    "Development data only (2010-2021); the sealed holdout is never touched.",
    "Rule 1 is judged by a Deflated Sharpe on the weekly concept-minus-placebo loss differential (N = every logged trial); fold-bootstrap CIs are undeflated diagnostics.",
    "Zone CIs are week-cluster bootstraps (zones within a week share placebo bars and overlap); residual dependence across weeks is not modelled.",
    "Linear head only: a null result does not exclude nonlinear concept interactions (that is Phase 4's question).",
    "Placebo rolls concept rows among candidates within (direction, session) strata; dependence of concepts on finer context is broken. The context-only variant is the reference for 'adds over context' (reported separately from 'beats placebo').",
)


def _excl_zero(ci: dict | None) -> int:
    """+1 if the CI is strictly above 0, -1 if strictly below, else 0."""
    if not ci or ci.get("lo") is None:
        return 0
    return 1 if ci["lo"] > 0 else (-1 if ci["hi"] < 0 else 0)


def premise_verdict(result: dict, zones: dict | None = None, *, head: str = "logit") -> dict:
    """Gate-2 summary. Rule 1 ('concepts beat placebo') = EVERY head passes the Deflated Sharpe test (`result["rule1"]`).
    'Adds over context-only' is reported separately; 'supported' needs both. `head` only picks which head's effect
    sizes fill the `effect` block; the status never depends on it."""
    comp = result["comparisons"][head]
    pm_ = PRIMARY[head]
    vs_p, vs_c = comp["concepts_vs_placebo"], comp["concepts_vs_context"]
    r1 = result["rule1"]
    beat, adds = bool(r1["rule1_pass"]), bool(r1["adds_over_context_all"])
    hs = comp.get("hard_vs_soft_concepts")
    if hs is None:
        leak = "No hard (flag/state) concepts among the features, so the soft-vs-hard leakage gap could not be measured."
    elif _excl_zero(hs[pm_]) < 0:
        leak = (f"LEAKAGE WARNING: soft (continuous) concepts beat hard flags by {-hs[pm_]['delta']:.4f} ({pm_}, CI excludes 0). "
                "The signal rides on continuous channels (distances, ages, scores) that can encode context; do not credit the hard concepts.")
    else:
        leak = (f"Hard concepts alone are as good as all concepts ({pm_} gap {hs[pm_]['delta']:+.4f}, CI includes 0 or favours hard): "
                "no sign that continuous channels carry the signal. Soft-vs-hard on a linear head is only a first diagnostic.")
    status = "supported" if beat and adds else ("beats_placebo_but_not_context" if beat else "not_supported")
    out = {
        "experiment": "P2.7 premise test (spec §10 exp 1 and 5)", "head": head, "status": status,
        "rule1_pass": beat, "concepts_beat_placebo": beat, "concepts_add_over_context": adds, "rule1": r1,
        "era_same_sign": r1["era_same_sign_all"],
        "effect": {"metric": pm_, "delta_concepts_over_placebo": vs_p[pm_]["delta"], "ci": [vs_p[pm_]["lo"], vs_p[pm_]["hi"]],
                   "auc_delta": vs_p["auc"]["delta"], "auc_ci": [vs_p["auc"]["lo"], vs_p["auc"]["hi"]],
                   "exp_R_delta": vs_p["exp_R"]["delta"], "exp_R_ci": [vs_p["exp_R"]["lo"], vs_p["exp_R"]["hi"]],
                   "p_rank_vs_placebo_draws": vs_p["p_rank"], "n_placebo_draws": result["config"]["n_placebo"], "n_folds": vs_p[pm_]["n_folds"],
                   "convention": "positive = concepts better (logloss/mse: placebo minus concepts)"},
        "vs_context_only": {"delta": vs_c[pm_]["delta"], "ci": [vs_c[pm_]["lo"], vs_c[pm_]["hi"]]},
        "concept_leakage_note": leak, "n_candidates": result["n_candidates"], "caveats": list(CAVEATS),
    }
    if zones is not None:
        a = zones["all"]
        out["zones"] = {"mean_R_real_minus_placebo": a["paired"]["mean_R"], "hit_rate_real_minus_placebo": a["paired"]["hit_rate"],
                        "zones_beat_random": _excl_zero(a["paired"]["mean_R"]) > 0, "real": a["real"], "placebo": a["placebo"]}
    return out


def render_report(result: dict, verdict: dict, zones: dict | None = None) -> str:
    f = lambda x: "n/a" if x is None else f"{x:+.4f}"  # noqa: E731
    e = verdict["effect"]
    L = ["# P2.7 premise test: concepts vs placebo", "",
         f"**Status: {verdict['status']}** | concepts beat placebo: {verdict['concepts_beat_placebo']} | adds over context-only: "
         f"{verdict['concepts_add_over_context']}", "",
         f"- {result['n_candidates']} candidates, {len(result['folds'])} purged walk-forward folds, base rate (label=+1) {result['base_rate']:.3f}",
         f"- {e['metric']} advantage over placebo: {f(e['delta_concepts_over_placebo'])}  CI [{f(e['ci'][0])}, {f(e['ci'][1])}]  ({e['convention']})",
         f"- AUC advantage: {f(e['auc_delta'])}  CI [{f(e['auc_ci'][0])}, {f(e['auc_ci'][1])}]; expected-R advantage: {f(e['exp_R_delta'])}  "
         f"CI [{f(e['exp_R_ci'][0])}, {f(e['exp_R_ci'][1])}]",
         *[f"- RULE 1 head {h['head']}: DSR {h['dsr']} (SR0 {h['sr0']}, weekly SR {h['sr_weekly']}, N={h['n_trials']}) beats placebo: {h['beats_placebo']}; "
           f"adds over context: {h['adds_over_context']}; era pre {h['era']['pre']['delta']} / post {h['era']['post']['delta']} same sign: {h['era_same_sign']}"
           for h in verdict["rule1"]["heads"]],
         f"- rule1_pass (every head): {verdict['rule1']['rule1_pass']}; reasons: {list(verdict['rule1']['reasons'])}",
         f"- rank among {e['n_placebo_draws']} placebo draws: p = {e['p_rank_vs_placebo_draws']:.3f}",
         f"- vs context-only: {f(verdict['vs_context_only']['delta'])}  CI [{f(verdict['vs_context_only']['ci'][0])}, {f(verdict['vs_context_only']['ci'][1])}]",
         f"- concept leakage: {verdict['concept_leakage_note']}", "", "## Variants (out-of-sample means over folds)", "",
         "| variant | n features | logloss | auc | exp_R (selected) | n selected | mse |", "|---|---|---|---|---|---|---|"]
    for k, v in result["variants"].items():
        m = v["mean"]
        L.append(f"| {k} | {v['n_features']} | " + " | ".join("n/a" if m.get(c) is None else f"{m[c]:.4f}" for c in ("logloss", "auc", "exp_R", "n_sel", "mse")) + " |")
    L += ["", "## Placebo", "", f"{result['config']['placebo_method']}, {result['config']['n_placebo']} draws, each logged as its own trial "
          "(candidate-row roll within direction x session: marginals and autocorrelation preserved; alignment with the label destroyed; context unshifted).", ""]
    if zones is not None:
        L += ["## FVG / OB vs matched random zones (net of executable-side spread)", "", "| set | n | fill rate | resolved | hit rate | mean R |", "|---|---|---|---|---|---|"]
        for k in [k for k in zones if k not in ("config", "n_zones", "n_evaluated")]:
            for side in ("real", "placebo"):
                s = zones[k][side]
                L.append(f"| {k}/{side} | {s['n']} | {s['fill_rate']} | {s['n_resolved']} | {s['hit_rate']} | {s['mean_R']} |")
            p = zones[k]["paired"]
            L.append(f"| {k}/paired real-placebo | | fill {f(p['fill_rate']['delta'])} | | hit {f(p['hit_rate']['delta'])} [{f(p['hit_rate']['lo'])}, {f(p['hit_rate']['hi'])}] "
                     f"| R {f(p['mean_R']['delta'])} [{f(p['mean_R']['lo'])}, {f(p['mean_R']['hi'])}] |")
        L += ["", f"Rules: {zones['config']}", ""]
    L += ["## Caveats", ""] + [f"- {c}" for c in verdict["caveats"]]
    return "\n".join(L) + "\n"


def write_report(path: Path, result: dict, verdict: dict, zones: dict | None = None) -> Path:
    """Markdown report at `path` plus the machine-readable verdict next to it (`<stem>.json`)."""
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(result, verdict, zones))
    path.with_suffix(".json").write_text(json.dumps({"verdict": verdict, "result": result, "zones": zones}, indent=2, sort_keys=True, allow_nan=False))
    return path


def build_parser():
    import argparse

    p = argparse.ArgumentParser(description="P2.7 premise test on REAL development data (run only after Gate 1 is applied and P2.3 setups are merged).")
    p.add_argument("--instrument", default="EUR_USD")
    p.add_argument("--tf", default="M5")
    p.add_argument("--start", type=dt.date.fromisoformat, required=True)
    p.add_argument("--end", type=dt.date.fromisoformat, required=True)
    p.add_argument("--candidates", type=Path, required=True, help="parquet of P2.3 candidates + P2.4 labels (label_candidates output)")
    p.add_argument("--out", type=Path, default=Path("reports/premise/report.md"))
    p.add_argument("--log", type=Path, default=None, help="trial log (default: the project trial log)")
    p.add_argument("--n-placebo", type=int, default=30)
    p.add_argument("--prior-trials", type=int, default=0, help="trials of other Phase 2 experiments to deflate over (d-0c31)")
    p.add_argument("--heads", default="logit,ridge")
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Real-run entry point. Loads DEVELOPMENT bars through the guarded loader only (never a holdout/unseal)."""
    from tcn_alpha.data import splits
    from tcn_alpha.smc import suite

    a = build_parser().parse_args(argv)
    utc = dt.timezone.utc
    start, end = (dt.datetime.combine(d, dt.time(), tzinfo=utc) for d in (a.start, a.end))
    bars = splits.load_bars(a.instrument, a.tf, start, end, purpose="development")
    res = suite.run_suite(bars, a.tf)
    cands = pl.read_parquet(a.candidates)
    cfg = PremiseConfig(n_placebo=a.n_placebo, heads=tuple(a.heads.split(",")), seed=a.seed)
    out = run_premise_test(cands, res.features, bars, config=cfg, log_path=a.log or trials.default_log_path(), prior_trials=a.prior_trials)
    zones = zone_vs_random(zones_from_events(res.events), bars)
    verdict = premise_verdict(out, zones, head=cfg.heads[0])
    write_report(a.out, out, verdict, zones)
    print(f"status={verdict['status']} report={a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
