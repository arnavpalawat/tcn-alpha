"""Synthetic labelled event streams + end-to-end harness runner (roadmap P3.4, gate G3).

Purpose: prove, before any real model exists, that the validation stack (purged walk-forward
CV, trial log, DSR, PBO, SPA) detects a planted edge, rejects no-edge data, and that purging
is what blocks a leakage trap.

Data model (all deterministic given `seed`)
- Business-time axis: `n_days` consecutive weekdays from 2014-01-06, `bars_per_day` equal bars
  per day. Bar i has a Gaussian return r_i ~ N(0, 1) (volatility 1 per bar, so unitless).
- Events: one every `stride` bars; event e enters at bar b (t0 = close of bar b) and is
  labelled over (b, b+horizon] (t1 = close of bar b+horizon). With horizon > stride the label
  intervals overlap, and the paths they share make neighbouring labels correlated, which is
  exactly what purging exists for. Event return: ret = sum(r over the span) + edge * sd_h * f0,
  sd_h = sqrt(horizon). Features f0..f{M-1} ~ N(0,1) iid; only f0 carries the planted edge
  (`edge` = expected signal return in units of the event's own volatility; edge=0 -> pure noise).
- Leakage trap: column `leak` is a time ordinal (event index scaled to [0,1]). It carries no
  information about the future by itself, but a nearest-neighbour model on it predicts a test
  event from the closest earlier training event, whose label overlaps the test event iff that
  training event was not purged.

Everything stays inside 2014-2015 (development years). `run_experiment` REQUIRES an explicit
`log_path` and refuses the project's real trial log; nothing here calls `splits.unseal`.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from tcn_alpha.validation import cv, stats, trials

UTC = dt.timezone.utc
DAY = dt.timedelta(days=1)
START = np.datetime64("2014-01-06")  # a Monday


@dataclass(frozen=True)
class Dataset:
    events: pl.DataFrame  # t0, t1 (UTC), ret
    x: np.ndarray  # n x M features (f0 = signal slot)
    leak: np.ndarray  # n, time ordinal
    ret: np.ndarray  # n event returns
    day: np.ndarray  # n business-day index of t0
    n_days: int
    seed: int
    edge: float


def make_dataset(
    seed: int, edge: float = 0.0, *, n_days: int = 400, bars_per_day: int = 12, stride: int = 2,
    horizon: int = 6, n_features: int = 12,
) -> Dataset:
    """Labelled event stream with overlapping (t0, t1) intervals; see module docstring."""
    if horizon <= stride:
        raise ValueError("horizon must exceed stride so label intervals overlap")
    rng = np.random.default_rng(seed)
    days = np.arange(START, START + np.timedelta64(int(n_days * 1.5) + 7, "D"))
    days = days[(days.astype("datetime64[D]").astype(int) + 3) % 7 < 5][:n_days]  # 1970-01-01 = Thu
    n_bars = n_days * bars_per_day
    hours = 24 // bars_per_day
    bar_ts = (
        days[:, None].astype("datetime64[us]")
        + (np.arange(1, bars_per_day + 1) * hours)[None, :].astype("timedelta64[h]")
    ).reshape(-1)  # close time of each bar, strictly increasing
    r = rng.standard_normal(n_bars)
    cum = np.concatenate([[0.0], np.cumsum(r)])  # cum[k] = sum r[:k]
    b = np.arange(0, n_bars - horizon, stride)
    n = b.size
    x = rng.standard_normal((n, n_features))
    ret = cum[b + 1 + horizon] - cum[b + 1] + edge * np.sqrt(horizon) * x[:, 0]  # span (b, b+horizon]
    t0 = pl.Series(bar_ts[b]).dt.replace_time_zone("UTC")
    t1 = pl.Series(bar_ts[b + horizon]).dt.replace_time_zone("UTC")
    events = pl.DataFrame({"t0": t0, "t1": t1, "ret": ret})
    return Dataset(events, x, np.linspace(0, 1, n), ret, b // bars_per_day, n_days, seed, edge)


def naive_folds(events: pl.DataFrame, *, test_span: dt.timedelta, first_test_start: dt.datetime) -> list[cv.Fold]:
    """DELIBERATELY LEAKY folds: train = every event with t0 < test start (ignores t1: no purge,
    no embargo). Exists only to demonstrate what purging prevents."""
    starts = events["t0"].to_list()
    out, ts, idx = [], first_test_start, 0
    while ts <= max(starts):
        te = ts + test_span
        test = [i for i, s in enumerate(starts) if ts <= s < te]
        train = [i for i, s in enumerate(starts) if s < ts]
        if test and train:
            out.append(cv.Fold(idx, train, test, ts, te))
            idx += 1
        ts = te
    return out


def make_folds(ds: Dataset, *, purge: bool = True, train_span: dt.timedelta | None = None,
               test_span: dt.timedelta = DAY, warmup_days: int = 60) -> list[cv.Fold]:
    first = min(ds.events["t0"].to_list()) + warmup_days * DAY
    if purge:
        return list(cv.walk_forward_folds(
            ds.events, test_span=test_span, train_span=train_span, first_test_start=first, min_train=30))
    if train_span is not None:
        raise ValueError("naive folds are expanding only")
    return naive_folds(ds.events, test_span=test_span, first_test_start=first)


def _signs(a: np.ndarray) -> np.ndarray:
    return np.where(a >= 0, 1.0, -1.0)


def ols_sign_positions(ds: Dataset, folds: list[cv.Fold]) -> np.ndarray:
    """Out-of-sample position (+-1) per event per feature (n x M; 0 outside any test fold).

    Model: per fold, one-feature least-squares fit of sign(ret) on f_j (a linear-probability
    rule), position = sign(fit). Trained on fold.train only.
    """
    x, y = ds.x, _signs(ds.ret)
    pos = np.zeros_like(x)
    for f in folds:
        tr, te = np.asarray(f.train), np.asarray(f.test)
        xm, ym = x[tr].mean(0), y[tr].mean()
        xc = x[tr] - xm
        slope = (xc * (y[tr] - ym)[:, None]).sum(0) / np.maximum((xc**2).sum(0), 1e-12)
        pos[te] = _signs(ym + slope * (x[te] - xm))
    return pos


def nn1_leak_positions(ds: Dataset, folds: list[cv.Fold]) -> np.ndarray:
    """OOS position (+-1) from a 1-nearest-neighbour rule on the `leak` time ordinal: copy the
    label sign of the closest training event."""
    y = _signs(ds.ret)
    pos = np.zeros(ds.ret.size)
    for f in folds:
        tr = np.asarray(f.train)
        order = tr[np.argsort(ds.leak[tr])]
        keys = ds.leak[order]
        for i in f.test:
            j = np.searchsorted(keys, ds.leak[i])
            cand = [c for c in (j - 1, j) if 0 <= c < order.size]
            best = min(cand, key=lambda c: abs(keys[c] - ds.leak[i]))
            pos[i] = y[order[best]]
    return pos


def daily_returns(ds: Dataset, pos: np.ndarray, folds: list[cv.Fold], cost: float = 0.0) -> np.ndarray:
    """Sum of event returns per business day over the OOS span, (n_oos_days,) or (n_oos_days, V).

    Overlap makes event returns serially dependent; aggregating to days keeps Sharpe/DSR
    inputs close to independent. Days without OOS events are exactly 0 (flat).
    """
    p = pos if pos.ndim == 2 else pos[:, None]
    pnl = p * ds.ret[:, None] - cost * np.abs(p)
    out = np.zeros((ds.n_days, p.shape[1]))
    np.add.at(out, ds.day, pnl)
    first = ds.day[folds[0].test[0]]
    out = out[first:]
    return out if pos.ndim == 2 else out[:, 0]


def random_entry_returns(ds: Dataset, folds: list[cv.Fold], seed: int = 0, cost: float = 0.0) -> np.ndarray:
    """Baseline: same events and exits, coin-flip direction (PLAN 5.5)."""
    rng = np.random.default_rng([seed, ds.seed, 7])
    pos = np.zeros(ds.ret.size)
    for f in folds:
        pos[f.test] = rng.choice([-1.0, 1.0], size=len(f.test))
    return daily_returns(ds, pos, folds, cost)


@dataclass
class ExperimentResult:
    experiment: str
    n_trials: int
    sharpes: np.ndarray  # per-period (daily) Sharpe of every variant
    best: int
    dsr: float  # honest-N deflated Sharpe of the selected variant
    psr_naive: float  # PSR(0) of the selected variant: what you'd report ignoring selection
    pbo: float
    spa_p: float  # Hansen consistent p-value vs random-entry baseline
    variants: list[dict] = field(default_factory=list)


def run_experiment(
    ds: Dataset, *, log_path, experiment: str | None = None, cost: float = 0.0,
    spans: tuple[int | None, ...] = (None, 90), n_boot: int = 300, pbo_blocks: int = 10,
) -> ExperimentResult:
    """Folds -> per-variant OOS daily returns -> log EVERY variant -> DSR(honest N), PBO, SPA.

    Variant grid = feature j (0..M-1) x training window in `spans` (days, None = expanding).
    `log_path` is mandatory and must not be the project's real trial log.
    """
    if log_path is None or log_path == trials.default_log_path():
        raise ValueError("run_experiment needs an explicit temp log_path (never the real trial log)")
    experiment = experiment or f"synthetic-seed{ds.seed}-edge{ds.edge}"
    cols, rets, fold_ids = [], [], []
    for span in spans:
        folds = make_folds(ds, train_span=None if span is None else span * DAY)
        rets.append(daily_returns(ds, ols_sign_positions(ds, folds), folds, cost))
        fold_ids.append([f.index for f in folds])
        cols += [(j, span, len(rets) - 1) for j in range(ds.x.shape[1])]
    n_oos = min(r.shape[0] for r in rets)
    perf = np.concatenate([r[-n_oos:] for r in rets], axis=1)  # T x V, aligned to the end
    sr = np.nan_to_num(np.array([stats.sharpe(perf[:, v]) for v in range(perf.shape[1])]))
    for v, (j, span, k) in enumerate(cols):
        trials.log_trial(
            experiment,
            {"model": "ols_sign", "feature": j, "train_span_days": span, "cost": cost,
             "edge_planted": ds.edge, "seed": ds.seed},
            folds=fold_ids[k], returns=perf[:, v], metrics={"sharpe": float(sr[v])},
            code_version="synthetic", log_path=log_path,
        )
    logged = trials.read_trials(experiment, log_path=log_path)
    n_trials = len(logged)  # honest count: every logged variant
    var = float(np.var([t["metrics"]["sharpe"] for t in logged], ddof=1))
    best = int(sr.argmax())
    dsr = stats.deflated_sharpe_ratio(perf[:, best], n_trials, var)
    psr = stats.probabilistic_sharpe_ratio(perf[:, best], 0.0)
    pbo = stats.pbo_cscv(perf, n_blocks=pbo_blocks).pbo
    bench = random_entry_returns(ds, make_folds(ds, train_span=None if spans[0] is None else spans[0] * DAY))[-n_oos:]
    spa = stats.spa_test(perf, bench, n_boot=n_boot, seed=ds.seed)
    return ExperimentResult(experiment, n_trials, sr, best, dsr, psr, pbo, spa.p_consistent,
                            [{"feature": j, "span": s} for j, s, _ in cols])


def leak_trap_tstat(ds: Dataset, *, purge: bool) -> float:
    """t-statistic of the mean OOS daily return of the nn1-on-`leak` rule (no real edge exists)."""
    folds = make_folds(ds, purge=purge)
    r = daily_returns(ds, nn1_leak_positions(ds, folds), folds)
    return float(r.mean() / r.std(ddof=1) * np.sqrt(r.size))


def main(argv: list[str] | None = None) -> None:
    """Reproduce the report numbers. Writes ONLY into --out (default: a fresh temp dir).

        TCN_ALPHA_DATA=$(mktemp -d) PYTHONPATH=src python3.12 -B -m tcn_alpha.validation.synthetic
    """
    import argparse
    import json
    import tempfile
    from pathlib import Path

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--noise-seeds", type=int, default=40)
    ap.add_argument("--edge-seeds", type=int, default=20)
    ap.add_argument("--edges", type=float, nargs="+", default=[0.1, 0.15])
    ap.add_argument("--leak-seeds", type=int, default=12)
    a = ap.parse_args(argv)
    out = a.out or Path(tempfile.mkdtemp(prefix="smc-harness-"))
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    for edge, n in [(0.0, a.noise_seeds)] + [(e, a.edge_seeds) for e in a.edges]:
        res = [run_experiment(make_dataset(s, edge), log_path=out / f"trials_edge{edge}.jsonl",
                              experiment=f"synthetic-seed{s}-edge{edge}") for s in range(n)]
        summary[str(edge)] = {
            "seeds": n, "n_trials_each": res[0].n_trials,
            "dsr_gt_0.95": float(np.mean([r.dsr > 0.95 for r in res])),
            "naive_psr_gt_0.95": float(np.mean([r.psr_naive > 0.95 for r in res])),
            "spa_p_lt_0.05": float(np.mean([r.spa_p < 0.05 for r in res])),
            "pbo_mean": float(np.mean([r.pbo for r in res])), "pbo_median": float(np.median([r.pbo for r in res])),
            "best_is_signal_feature": float(np.mean([r.best % ds_features() == 0 for r in res])),
        }
    for purge in (True, False):
        t = [leak_trap_tstat(make_dataset(s), purge=purge) for s in range(a.leak_seeds)]
        summary[f"leak_purge_{purge}"] = {"seeds": a.leak_seeds, "mean_t": float(np.mean(t)), "min_t": float(np.min(t)),
                                           "max_t": float(np.max(t))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"written to {out}")


def ds_features() -> int:
    return 12  # default n_features of make_dataset; variant v has feature v % n_features


if __name__ == "__main__":
    main()
