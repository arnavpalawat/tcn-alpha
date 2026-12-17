# P3.4 validation-harness verification on synthetic data (gate G3)

Question: does the harness (purged walk-forward CV, trial log, DSR, PBO, SPA) detect a planted
edge, reject no-edge data, and does purging actually block leakage, before any real model exists?

Code: `src/tcn_alpha/validation/synthetic.py`. Tests: `tests/validation/test_harness.py` (about 12 s).

## Setup

- 400 business days (2014-2015, development years only), 12 bars/day, one event every 2 bars,
  label horizon 6 bars, so every label interval [t0, t1] overlaps about 3 neighbours (2,397 events).
- Event return = sum of Gaussian bar returns over (t0, t1] plus `edge * sqrt(6) * f0`, where f0 is
  one of 12 iid N(0,1) features. Only f0 carries the edge. `edge` is in units of the event's own
  volatility (0.15 = a 15%-of-sigma expected return at one standard deviation of the feature).
- Strategy grid (24 variants, every one logged to a temp trial log): feature j (12) x training window
  (expanding, 90 days). Model per fold: one-feature least-squares fit of sign(return), position =
  sign(fit). Purged walk-forward, 60-day warm-up, 1-day test windows, OOS returns summed per day.
- Selected variant = best OOS Sharpe. DSR uses the honest N = count of logged trials (24) and the
  variance of the logged Sharpe ratios. PBO = CSCV with 10 blocks over the 24 variants. SPA (Hansen,
  consistent p-value, 300 stationary-bootstrap draws) is against a random-entry baseline (same events
  and exits, coin-flip direction).

## Results (seeds 0..N-1, `python -m tcn_alpha.validation.synthetic`)

| scenario | seeds | DSR > 0.95 | naive PSR(0) > 0.95 | SPA p < 0.05 | PBO mean (median) | best variant = f0 |
|---|---|---|---|---|---|---|
| no edge (0.0) | 40 | 5% (false positive) | 40% | 7.5% | 0.46 (0.48) | 5% (chance 8%) |
| edge 0.10 | 20 | 20% | 90% | 40% | 0.14 (0.08) | 90% |
| edge 0.15 | 20 | 80% (power) | 100% | 85% (power) | 0.01 (0.00) | 100% |

- No-edge false-positive rates sit near nominal (DSR 5%; SPA 7.5%, 3/40, within binomial noise of 5%).
- Ignoring selection is the failure DSR exists for: the PSR of the best of 24 noise variants is
  "significant" 40% of the time.
- Edge 0.10 is near the detection floor for 400 days with 24 trials (DSR 20%); edge 0.15 is detected
  80-85% of the time. PBO is about 0.5 on noise (theory for exchangeable variants) and about 0 with a
  real edge.
- DSR falls monotonically with N (test: N = 1, 10, 100, 1000, 10000 on one planted-edge series).

## Leakage trap

Feature `leak` is a time ordinal with no information about the future. A 1-nearest-neighbour rule on
it copies the label of the closest training event. t-statistic of mean OOS daily return, 12 seeds,
pure-noise returns:

| folds | mean t | range |
|---|---|---|
| purged (`walk_forward_folds`) | 0.30 | -1.4 .. 2.4 |
| purge deliberately off (`naive_folds`: train = all t0 < test start) | 4.29 | 2.9 .. 5.9 |

Purging removes the whole effect, so it is load-bearing. The test also asserts that every naive
fold contains training labels whose t1 reaches into the test window and that no purged fold does.

## Reproduce

    TCN_ALPHA_DATA=$(mktemp -d) PYTHONPATH=src python3.12 -B -m tcn_alpha.validation.synthetic [--out DIR]

About 65 s. Writes only to `--out` (default: a new temp dir): per-scenario trial logs and
`summary.json`. Tests: `python3.12 -m pytest -q -p no:cacheprovider tests/validation`.

## Isolation

The runner requires an explicit `log_path` and raises on `None` or on `trials.default_log_path()`.
`TCN_ALPHA_DATA` points at a temp dir for the command and is monkeypatched (with `TCN_ALPHA_ROOT`) in every
test. Nothing calls `splits.unseal` or uses `purpose="holdout"`; all event times are in 2014-2015 so
`guard` never sees sealed dates. A test asserts the redirected data dir is never created.

## Limits

Synthetic Gaussian returns, one model family, one daily aggregation. The harness is validated, not
any market claim. Effective independent trials in the grid are fewer than 24 (the two training
windows are correlated), so DSR with N=24 is conservative here.
