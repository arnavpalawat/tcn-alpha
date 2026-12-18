# Gate 2 verdict: UNMAPPED

Reason: rule 1 fails, rule 2 fails, rules 2-5 passing 3, pivot fails: not covered by GO/PIVOT/STOP (d-d3c6, d-bfa3, d-e7e2); user decision.

> 'MOSTLY' (user decision d-bfa3): GO requires rule 1 to pass AND at least 3 of rules 2-5 to pass, with rule 2 (beats matched random entries) among them. Rule 5 is judged only over the rules among 1-3 that pass.
>
> PIVOT (user decision d-e7e2): requires BOTH a time/volatility bucket surviving AND the directional London-open test surviving. Combinations not covered by GO/PIVOT/STOP are reported as UNMAPPED; the user decides.

## Pre-registered rules (dev years 2010-2021)

| rule | pre-registered wording | measured | threshold | result |
|---|---|---|---|---|
| rule1 | (1) PREMISE P2.7: model on causal SMC concept features beats matched placebo features out-of-sample, significant after deflation for all variants tried. | min head DSR 6e-05 over 2 head(s), N=813; every head must pass | DSR >= 0.95 for every head | FAIL |
| rule2 | (2) P2.5: rule-only SMC setups beat random entries with identical exits and OANDA costs on >=60% of walk-forward folds, with significant Deflated Sharpe. | folds 21/48 won (0.438); DSR 0.377 (N=813, T_eff 881.200, SR0 0.013, SR var 2e-05 from variant_differentials) [primary variant default] | fold-win >= 0.6 (>= 5 trades/fold) AND DSR >= 0.95 | FAIL |
| rule3 | (3) P2.5: SMC zones (OB/FVG) beat matched random zones. | SPA p 0.000 vs placebo zones (mean diff 0.108 R) [primary variant] | SPA p < 0.05 and mean diff > 0 | PASS |
| rule4 | (4) PBO < 0.5 across strategy variants. | PBO 0.051 over 5 variants, 620 weekly bins | PBO < 0.5 | PASS |
| rule5 | (5) Same sign before and after 2013 (data-era break). | rule3: same sign | effect (not raw SMC mean) has the same sign pre / from 2013-01-01 for every passing rule among 1-3 | PASS |
| pivot | PIVOT TEST: 'survives' = mean |move| >= 1.5x round-trip cost with BH-corrected q<0.05, plus one directional test (trade the first move after the session open) net of exec costs. | buckets surviving: 14/20 (best ratio 17.762); directional surviving: 0/2 | mean|move| >= 1.5x exec cost, BH q < 0.05, AND directional test net of exec costs > 0 (q < 0.05) | FAIL |

Outcome: **UNMAPPED**. Rules 2-5 passing: 3 of 4; rule 1 FAIL; pivot test FAIL.

## Rule 2 DSR of record (recomputed after all runs, d-1eb3)

N = 813 trials in the final log; SR variance = max(variant differentials 2e-05, pooled per-trade-R trials 1e-05) = 2e-05 (variant_differentials).

| variant | pairs | T_eff | SR/trade | SR0 | DSR (record) | DSR (in-run, provisional) | fold wins | rule 2 |
|---|---|---|---|---|---|---|---|---|
| default | 883 | 881.200 | 2e-03 | 0.013 | 0.377 | 1e-03 | 21/48 | FAIL |
| nohtf | 1900 | 1879.851 | 5e-03 | 0.013 | 0.371 | 0.388 | 19/48 | FAIL |
| rr1 | 534 | 534 | 6e-03 | 0.013 | 0.432 | 0.462 | 25/48 | FAIL |
| rr1_nohtf | 1090 | 1083.979 | 0.013 | 0.013 | 0.505 | 0.555 | 24/48 | FAIL |
| wide | 4655 | 4485.401 | 7e-03 | 0.013 | 0.343 | 0.409 | 26/49 | FAIL |

Per variant, rules 3 and 5 (primary variant is the one scored above):

| variant | rule 3 SPA p | rule 3 | era diff pre (R) | era diff post (R) | same sign (rand) | same sign (zone) |
|---|---|---|---|---|---|---|
| default | 0.000 | PASS | 0.023 | -4e-03 | False | True |
| nohtf | 0.000 | PASS | -0.018 | 0.011 | False | True |
| rr1 | 3e-03 | PASS | 0.079 | -0.018 | False | True |
| rr1_nohtf | 0.000 | PASS | -0.037 | 0.029 | False | True |
| wide | 0.000 | PASS | -0.041 | 0.025 | False | True |

## Descriptive (informational, NOT tests)

| variant | candidates | usable | mean R (after costs) | trades pre-2013 | trades 2013+ | share overlapping | one-position share |
|---|---|---|---|---|---|---|---|
| default | 896 | 883 | -0.165 | 212 | 671 | 2e-03 | 0.999 |
| nohtf | 1932 | 1900 | -0.163 | 455 | 1445 | 0.025 | 0.987 |
| rr1 | 536 | 534 | -0.202 | 136 | 398 | 0.000 | 1 |
| rr1_nohtf | 1098 | 1090 | -0.195 | 261 | 829 | 0.015 | 0.993 |
| wide | 4738 | 4655 | -0.177 | 1173 | 3482 | 0.097 | 0.951 |

- rule 1 head logit: min detectable weekly Sharpe (80% power, normal approx.) 0.287 vs SR0 0.159, 374 weekly bins
- rule 1 head ridge: min detectable weekly Sharpe (80% power, normal approx.) 0.305 vs SR0 0.176, 374 weekly bins
- rule 2: min detectable per-trade differential Sharpe 0.097 (= 0.110 R/trade at SD 1.139) vs SR0 0.013, T_eff 881.200

## Provenance

- code git sha: 29bf9404a96a8dda999e69c5683ca180c2cacc47; pipeline sha in manifest: 29bf9404a96a8dda999e69c5683ca180c2cacc47
- run_id: p2-29bf940-M5-2010-2021; manifest sha256: e46eebbb67132b427b55f138eb2cec2f9c0a34ad7f918f35e1f2273c802f6f03
- trial log: /Users/arnavpalawat/code/personal/tcn-alpha/data/derived/p2/g2-29bf940-M5-2010-2021/g2_trials.jsonl (813 lines)
- d-d3c6: G2 PRE-REGISTRATION
- d-0c31: G2 PRE-REGISTRATION AMENDMENT
- d-df29: weekend-exit interpretation
- d-1eb3: G2 method interpretations
- d-bfa3: G2 'mostly' (rule 2 required)
- d-e7e2: G2 outcome mapping, UNMAPPED, run order
