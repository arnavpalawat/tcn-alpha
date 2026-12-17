# P2.5 baselines: rule-only SMC vs matched placebos, net of costs

Status: harness built and tested on synthetic data only. No real-data results exist yet. The real run
happens after Gate 1 (data QA) and after P2.3 (setup generator) is merged, launched by the lead.

Code: `src/tcn_alpha/research/baselines.py`. Tests: `tests/research/test_baselines.py`.

## Planned report (`report.md`, written by `render_report`)

1. Configuration and every exclusion count (warmup, null t0/t1, censored, `entry_beyond_barrier`).
2. Label vs engine consistency (`label_candidates` against `run_backtest` on the same candidates).
3. Net-of-cost metrics per trade in R: hit rate (net R > 0), mean R, Sharpe per trade, for the real
   candidates and the mean over placebo draws.
4. Real vs the placebo-draw distribution: p5..p95 of each metric, the real value's percentile, one-sided p.
5. Hansen SPA on per-trade R: real vs random entries, real vs placebo zones, real vs always-flat.
6. Placebo coverage, and a per-fold table over `walk_forward_folds` test windows.

## Arms

| arm | what is held fixed | what is randomised |
|---|---|---|
| real | candidate SL/TP, tf, horizon | nothing (every candidate is a trade) |
| random_entry | direction, SL/TP pip distances, tf, horizon, killzone, UTC month | decision bar; excluded within +-12 bars of any real candidate |
| placebo_zone | S3 anchor and timing, direction, zone height, SL/TP pip distances, killzone gate, W2 window | zone distance from price (drawn from the real distances, same tf and direction) |

Reading the two baselines: `random_entry` asks whether SMC entries beat unconditional entries with the
same exits. `placebo_zone` shares the sweep and structure-shift context, so it isolates the zone itself.
An edge that lives in the context beats `random_entry` but not `placebo_zone` (tested on a synthetic
context-edge market).

## Known approximations

- Placebo zones mirror the generator's killzone, news-blackout and rollover gates; the session features are
  an argument (`session_gate_features`), so a run with `session_features=None` is not comparable.
- A placebo zone that is never tapped yields no trade, so placebo n per draw is below real n; the per-draw
  distribution is over those subsets and the SPA pairs only candidates with a placebo.
- The engine fills a time exit at the next bar open, the label at the bar close; they differ by the
  open/close gap (weekend gaps), hence `--time-tol-R`. Awaiting `fix/label-time-exit`, after which the default tolerance is 1e-6 for time
  exits too (the CLI default already is).
- Trial count: each arm of each `run_baselines` call is one trial (`p2_5/rule_only`, `p2_5/random_entry`,
  `p2_5/placebo_zone`) with the full config, the generator's `SetupParams`, per-trade R and the fold ids.
