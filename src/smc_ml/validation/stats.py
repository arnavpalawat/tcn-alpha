"""Overfitting-aware performance statistics: PSR/DSR, PBO (CSCV), SPA.

Sharpe ratios inside PSR/DSR are per-period (NOT annualized); pass per-period
returns and per-period benchmark values. Kurtosis is the raw (non-excess)
moment, 3 for a Gaussian. Requires numpy (see report: not yet in pyproject).

Sources (formulas implemented from the papers' published form; see each
docstring for what was cross-checked and what was not):
- Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio", J. Portfolio Mgmt 40(5).
- Bailey, Borwein, Lopez de Prado & Zhu (2017), "The Probability of Backtest
  Overfitting", J. Computational Finance 20(4).
- Hansen (2005), "A Test for Superior Predictive Ability", JBES 23(4).
- Politis & Romano (1994), "The Stationary Bootstrap", JASA 89.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


def sharpe(returns, periods_per_year: float | None = None, ddof: int = 1) -> float:
    """Mean / std of per-period returns, times sqrt(periods_per_year) if given."""
    r = np.asarray(returns, dtype=float)
    sd = r.std(ddof=ddof)
    if r.size < 2 or sd <= 1e-12 * max(abs(r.mean()), 1e-300):
        return float("nan")
    sr = r.mean() / sd
    return float(sr * math.sqrt(periods_per_year)) if periods_per_year else float(sr)


def _moments(r: np.ndarray) -> tuple[float, float]:
    """Population skewness and raw kurtosis."""
    d = r - r.mean()
    m2 = np.mean(d**2)
    return float(np.mean(d**3) / m2**1.5), float(np.mean(d**4) / m2**2)


def probabilistic_sharpe_ratio(
    returns=None, sr_benchmark: float = 0.0, *, sr: float | None = None, n: int | None = None,
    skew: float | None = None, kurtosis: float | None = None,
) -> float:
    """PSR(SR*) = Phi( (SR - SR*) sqrt(T-1) / sqrt(1 - g3*SR + (g4-1)/4 * SR^2) ).

    Bailey & Lopez de Prado (2014), eq. for PSR (g3 skewness, g4 raw kurtosis,
    SR per-period, T observations). Pass `returns`, or the pre-computed
    sr/n/skew/kurtosis (skew=0, kurtosis=3 default for the latter).
    """
    if returns is not None:
        r = np.asarray(returns, dtype=float)
        sr, n = sharpe(r), r.size
        skew, kurtosis = _moments(r)
    if sr is None or n is None:
        raise ValueError("give returns, or sr and n")
    skew = 0.0 if skew is None else skew
    kurtosis = 3.0 if kurtosis is None else kurtosis
    denom = 1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr**2
    if denom <= 0:
        return float("nan")
    return _N.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / math.sqrt(denom))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """E[max SR] over N independent zero-edge trials (the DSR benchmark SR0).

    SR0 = sqrt(V) * ((1-g) Phi^-1(1 - 1/N) + g Phi^-1(1 - 1/(N e))), g = Euler-Mascheroni
    (Bailey & Lopez de Prado 2014, False Strategy theorem / eq. for SR0).
    `sr_variance` is the cross-sectional variance of the N trial Sharpe ratios
    (per-period units). N=1 gives 0.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if n_trials == 1:
        return 0.0
    return math.sqrt(sr_variance) * (
        (1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / n_trials)
        + EULER_GAMMA * _N.inv_cdf(1 - 1 / (n_trials * math.e))
    )


def deflated_sharpe_ratio(returns, n_trials: int, sr_variance: float) -> float:
    """DSR = PSR(SR0) with SR0 = expected_max_sharpe(n_trials, sr_variance).

    Bailey & Lopez de Prado (2014). `returns` is the selected strategy's
    per-period series; `n_trials` the honest count (see trials.count_trials);
    `sr_variance` the variance of per-period Sharpe ratios across trials.
    """
    return probabilistic_sharpe_ratio(returns, expected_max_sharpe(n_trials, sr_variance))


@dataclass(frozen=True)
class PBOResult:
    pbo: float
    logits: np.ndarray  # lambda_c = ln(w_c / (1 - w_c)) per combination
    n_combinations: int


def pbo_cscv(perf, n_blocks: int = 16) -> PBOResult:
    """Probability of Backtest Overfitting via CSCV (Bailey, Borwein, Lopez de Prado & Zhu 2017).

    `perf` is a T x N matrix of per-period returns (N strategy variants). Rows are cut
    into S=n_blocks equal contiguous blocks (leftover rows at the end dropped). For every
    choice of S/2 blocks as in-sample J: n* = argmax in-sample Sharpe; w = rank of n* on the
    out-of-sample (complement) Sharpe among N, divided by N+1 (average rank on ties);
    logit = ln(w/(1-w)). PBO = share of combinations with logit <= 0.
    Performance metric is the Sharpe ratio (paper allows others).
    """
    m = np.asarray(perf, dtype=float)
    if m.ndim != 2 or m.shape[1] < 2:
        raise ValueError("perf must be T x N with N >= 2")
    s = n_blocks
    if s < 2 or s % 2:
        raise ValueError("n_blocks must be even and >= 2")
    t = m.shape[0] // s
    if t < 2:
        raise ValueError("too few rows for n_blocks")
    blocks = m[: t * s].reshape(s, t, -1)
    sums, sumsq = blocks.sum(1), (blocks**2).sum(1)  # (S, N)

    def sr(idx: np.ndarray) -> np.ndarray:
        cnt = idx.shape[1] * t
        mu = sums[idx].sum(1) / cnt
        var = (sumsq[idx].sum(1) / cnt - mu**2) * cnt / (cnt - 1)
        return mu / np.sqrt(np.maximum(var, 1e-300))

    combos = np.array(list(itertools.combinations(range(s), s // 2)))
    full = np.arange(s)
    comp = np.array([np.setdiff1d(full, c) for c in combos])
    is_sr, oos_sr = sr(combos), sr(comp)
    nstar = is_sr.argmax(1)
    v = oos_sr[np.arange(len(combos)), nstar][:, None]
    rank = (oos_sr < v).sum(1) + ((oos_sr == v).sum(1) + 1) / 2.0  # average rank, 1..N
    w = rank / (m.shape[1] + 1)
    logits = np.log(w / (1 - w))
    return PBOResult(float((logits <= 0).mean()), logits, len(combos))


@dataclass(frozen=True)
class SPAResult:
    statistic: float
    p_lower: float
    p_consistent: float  # Hansen's recommended p-value
    p_upper: float  # equivalent to a studentized White Reality Check
    best_index: int


def _stationary_indices(n: int, n_boot: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis & Romano (1994) stationary bootstrap indices, shape (n_boot, n), wrapping circularly."""
    q = 1.0 / mean_block
    new = rng.random((n_boot, n)) < q
    new[:, 0] = True
    draws = rng.integers(0, n, size=(n_boot, n))
    t = np.arange(n)
    last = np.maximum.accumulate(np.where(new, t, 0), axis=1)
    base = np.take_along_axis(draws, last, axis=1)
    return (base + t - last) % n


def spa_test(
    strategies, benchmark=None, *, n_boot: int = 1000, mean_block: float | None = None,
    seed: int = 0,
) -> SPAResult:
    """Hansen (2005) Superior Predictive Ability test; H0: no strategy beats the benchmark.

    `strategies`: T x K per-period returns (or any performance series, higher better);
    `benchmark`: length-T series (default zeros = always-flat; pass a random-entry
    baseline's returns otherwise). d_k,t = strategy_k,t - benchmark_t. Statistic
    T = max(max_k sqrt(n) dbar_k / w_k, 0), w_k^2 the stationary-bootstrap variance of
    sqrt(n) dbar_k. Bootstrap draws are re-centred by g(dbar): lower g = max(dbar,0);
    consistent g = dbar if sqrt(n) dbar_k / w_k >= -sqrt(2 log log n) else 0; upper g = dbar.
    Default mean block = n**(1/3). Recentring cross-checked against arch's
    SPA implementation (arch.bootstrap.SPA); the original paper was not opened.
    """
    x = np.asarray(strategies, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n, k = x.shape
    if n < 3:
        raise ValueError("need at least 3 observations")
    b = np.zeros(n) if benchmark is None else np.asarray(benchmark, dtype=float)
    if b.shape != (n,):
        raise ValueError("benchmark must have length T")
    d = x - b[:, None]
    dbar = d.mean(0)
    rng = np.random.default_rng(seed)
    idx = _stationary_indices(n, n_boot, mean_block or n ** (1 / 3), rng)
    boot = np.stack([d[:, j][idx].mean(1) for j in range(k)], axis=1)  # (B, K)
    omega = np.maximum(np.sqrt(n) * boot.std(0, ddof=1), 1e-300)
    z_obs = np.sqrt(n) * dbar / omega
    stat = max(float(z_obs.max()), 0.0)
    thresh = -math.sqrt(2 * math.log(math.log(n)))

    def pval(g: np.ndarray) -> float:
        tb = np.maximum((np.sqrt(n) * (boot - g) / omega).max(1), 0.0)
        return float((tb >= stat).mean())  # >= so a statistic clipped at 0 gives p = 1

    return SPAResult(
        stat,
        pval(np.maximum(dbar, 0.0)),
        pval(np.where(z_obs >= thresh, dbar, 0.0)),
        pval(dbar),
        int(z_obs.argmax()),
    )
