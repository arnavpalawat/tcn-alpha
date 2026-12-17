# P2.6 detector-level experiments (planned reports)

Harness: `src/tcn_alpha/research/detector_experiments.py`. Tests: `tests/research/test_detector_experiments.py`
(synthetic bars only). **No report exists here yet**: the harness has not been run on real data. It waits for Gate 1
(detector contracts are still being fixed). Spec: `docs/smc-spec.md` §10 experiments 2, 4, 6.

Planned files (written by `write_reports`; each table also as CSV):

| File | Question | Design |
| --- | --- | --- |
| `round_numbers.md` | Do 00/50 crossings continue further or faster than crossings of a placebo grid? (Osler SR 150 replication, experiment 2) | Close-crossing of 100-pip lines (00) and 100-pip lines offset 50 (50) vs the 17-pip grid offset 5 (lines within 2 pips of a 00/50 line dropped). Forward move at fixed horizons, pips and ATR, plus time-to-5-pips. Real minus placebo with day-cluster bootstrap CI, gross and net of the cost model round trip. |
| `sweep_outcomes.md` | How often is a level breach a wick sweep, a failed breakout or a held breakout, and does the class predict the forward move, for real levels vs placebo levels? (experiment 4) | Base rates by group, level type, session and penetration-depth bucket (ATR). Forward return from the class-resolution bar in the class-implied direction (reversal for wick/failed, continuation for held), real vs placebo, net of costs. |
| `displacement.md` | Does a displacement bar continue, net of bid/ask, beyond matched ordinary bars? (experiment 6) | Matched controls on session, ATR[t-1] regime and body direction; same horizons; displacement minus control and vs zero, net of costs. |

Conventions: every metric is signed in the trade direction and measured from the signal bar close on the executable
side (`exec_pips`), mid-to-mid (`gross_pips`), or gross minus the cost model round trip (`net_pips`). Every compared
(configuration, horizon, metric) row is one trial in the shared trial log (experiments `p2_6_round_numbers`,
`p2_6_sweep_outcomes`, `p2_6_displacement`), so the DSR sees the honest number of looks.

Real run (after G1, development years only):

```
python -m tcn_alpha.research.detector_experiments --i-confirm-gate1-passed --instrument EUR_USD --tf M5 \
    --start 2018-01-01 --end 2019-01-01 --out reports/experiments
```
