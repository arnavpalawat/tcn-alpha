# SMC concepts: research and importance ranking

Research into Smart Money Concepts (SMC/ICT) for the tcn-alpha project, which trades EURUSD intraday and
scalps, trains on Dukascopy bid/ask ticks, uses a concept-bottleneck network, and aims at live trading.
**Building from this?** Use [docs/smc-spec.md](../../docs/smc-spec.md), the causal, parameterized detector spec distilled from these files.
Every concept is scored with the same rubric, [RUBRIC.md](RUBRIC.md). The composite weights evidence (E)
and causal definability (D) above popularity (P), so **a high rank means "worth building", not "proven
edge"**.

| File | Scope |
|---|---|
| [01-market-structure.md](01-market-structure.md) | Swings, BOS, CHoCH, MSS, internal/external, dealing range, HTF bias |
| [02-liquidity.md](02-liquidity.md) | BSL/SSL, PDH/PDL, session levels, round numbers, sweeps, inducement |
| [03-imbalances-and-zones.md](03-imbalances-and-zones.md) | FVG, IFVG, BPR, order blocks, breakers, mitigation |
| [04-premium-discount-and-entry-models.md](04-premium-discount-and-entry-models.md) | Premium/discount, OTE, named ICT models, Wyckoff lineage |
| [05-time-and-sessions.md](05-time-and-sessions.md) | Killzones, session opens, news, rollover, fix, DST |
| [06-evidence-and-ml-prior-art.md](06-evidence-and-ml-prior-art.md) | Direct SMC studies, FX TA decay, data-snooping controls, open-source libs, CBMs, costs |

## Merged ranking

Composite = 0.20·P + 0.30·E + 0.25·D + 0.25·F. Tiers: S ≥ 4.0, A ≥ 3.4, B ≥ 2.8, C below that.
All composites were recomputed from the per-axis scores and match the source files.

### Tier S: build first
| # | Concept | P | E | D | F | Score | Src |
|---|---|---|---|---|---|---|---|
| 1 | Killzones as session/volatility windows | 5 | 4 | 5 | 4 | 4.45 | 05 |
| 2 | Session opens (London/NY) as liquidity-ramp events | 4 | 4 | 5 | 4 | 4.25 | 05 |
| 3 | Previous day/week/month highs and lows | 5 | 3 | 5 | 4 | 4.15 | 02 |
| 4 | Round numbers / big figures (00/50 and the stop zone just beyond) | 3 | 4 | 5 | 4 | 4.05 | 02 |
| 5 | High-impact news as volatility/cost regime and blackout | 3 | 4 | 4 | 5 | 4.05 | 05 |

### Tier A: core concept neurons and inputs
| # | Concept | P | E | D | F | Score | Src |
|---|---|---|---|---|---|---|---|
| 6 | Swing high/low (n-bar fractal, stamped at confirmation) | 5 | 3 | 4 | 4 | 3.90 | 01 |
| 7 | BOS | 5 | 3 | 4 | 4 | 3.90 | 01 |
| 8 | HTF bias alignment (completed HTF bars only) | 5 | 3 | 4 | 4 | 3.90 | 01 |
| 9 | Displacement ¹ | 5 | 3 | 4 | 4 | 3.90 | 04 |
| 10 | Structure state / trend label | 5 | 2 | 4 | 5 | 3.85 | 01 |
| 11 | Asian range (and its sweep) | 5 | 2 | 5 | 4 | 3.85 | 05 |
| 12 | 5pm NY rollover spread blowout | 2 | 3 | 5 | 5 | 3.80 | 05 |
| 13 | FVG fill / mitigation state | 4 | 2 | 5 | 4 | 3.65 | 03 |
| 14 | BSL / SSL (generic resting liquidity pools) | 5 | 3 | 3 | 4 | 3.65 | 02 |
| 15 | FVG (3-candle imbalance) | 5 | 2 | 5 | 3 | 3.60 | 03 |
| 16 | Session highs/lows (Asia/London/NY) | 5 | 2 | 4 | 4 | 3.60 | 02 |
| 17 | Unswept-level state / draw on liquidity | 5 | 2 | 4 | 4 | 3.60 | 02 |
| 18 | FVG minimum-size filter (ATR or spread multiple) | 3 | 3 | 4 | 4 | 3.50 | 03 |
| 19 | Internal vs external structure | 4 | 2 | 4 | 4 | 3.40 | 01 |
| 20 | Mitigation (first touch / zone invalidation) | 4 | 2 | 5 | 3 | 3.40 | 03 |
| 21 | Midnight open and 8:30 open | 4 | 2 | 5 | 3 | 3.40 | 05 |
| 22 | WM/Reuters 4pm London fix (non-ICT) | 1 | 4 | 5 | 3 | 3.40 | 05 |

¹ Displacement was scored twice: 3.90 in 04 and 3.40 in 01 (P 4 / E 2 there). The higher score is listed;
it is tier A either way.

### Tier B: useful context, derived features or evaluation slices
| Concept | Score | Src |
|---|---|---|
| Sweep vs genuine breakout (wick, close-through, multi-bar) | 3.35 | 02 |
| CHoCH | 3.35 | 01 |
| Magnitude-filtered swings (ATR/zigzag) | 3.30 | 01 |
| Premium/discount vs 50% equilibrium | 3.15 | 04 |
| Equal highs/lows | 3.10 | 02 |
| Order block (last opposing candle before displacement) | 3.10 | 03 |
| Hour-of-day return/order-flow seasonality (non-ICT) | 3.10 | 05 |
| Turtle Soup | 2.95 | 02 |
| CRT (Candle Range Theory) | 2.95 | 04 |
| Wyckoff spring/upthrust (mechanical) | 2.95 | 04 |
| True day / true week open | 2.95 | 05 |
| Dealing range | 2.90 | 01 |
| OB validity filters | 2.90 | 03 |
| Supply/demand zones | 2.90 | 04 |
| Silver Bullet windows | 2.90 | 05 |
| Consequent encroachment (FVG 50%) | 2.85 | 03 |
| Sweep → CHoCH → return to OB/FVG | 2.85 | 04 |

### Tier C: drop, or derive from higher tiers
Power of 3 / AMD (2.65) · MSS (2.60) · Judas swing (2.60) · Silver Bullet as entry pattern (2.60) ·
liquidity voids (2.40) · ICT macros (2.40) · OTE 62–79% (2.35) · IFVG (2.15) · standard-deviation
projections (2.15) · breaker block (2.10) · inducement (2.10) · ICT 2022 model (2.10) · weekly profiles
(2.10) · BPR (1.95) · volume imbalance (1.95) · rejection block (1.95) · strong/weak high/low (1.90) ·
PD-array matrix (1.90) · unicorn model (1.90) · Wyckoff schematic (1.65) · mitigation block (1.45) ·
propulsion block (1.45)

## What the six reports agree on

1. **No peer-reviewed evidence shows an SMC edge in FX.** The few controlled tests found nothing: FVG
   against matched random zones, Power of 3 on gold, ICT models on NQ, Asia-session sweeps on MNQ.
   The positive numbers come from vendors and leave out costs and out-of-sample splits.
2. **The evidence is about time and order clustering, not direction.** Session and news seasonality
   (Andersen & Bollerslev, Ito & Hashimoto) and stop/take-profit clustering at round numbers (Osler, NY
   Fed) are documented. They describe volatility, cost and where moves accelerate, not which way price
   goes. The tier-S list reflects this.
3. **SMC mostly renames Wyckoff and supply/demand.** What it adds is price-only definitions that can be
   written precisely (FVG, sweep, BOS/CHoCH). That is good for detectors, but none of them is validated.
4. **FX technical-rule profits decayed by the early 1990s** (Neely, Weller & Ulrich, daily frequency).
   Expect any edge to be small, intraday and expensive to capture.

## Implications for the concept-bottleneck model

- **Neurons (supervised by causal detectors):** structure state (entry TF and HTF), BOS, CHoCH,
  displacement, sweep (wick, multi-bar, or held breakout, confirmed with lag N), FVG plus fill state.
  One sweep neuron covers springs, upthrusts, CRT candle 2 and the 2022-model sweep stage.
- **Deterministic inputs (not learned):** time of day and killzone on NY time with tz-aware DST,
  distance to PDH/PDL/PWH/PWL, distance to session levels, distance to round numbers, the unswept-level
  registry, position in the dealing range as a continuous value, spread, ATR, and a news-blackout flag.
  These also serve as the non-SMC context that 06 says reduces concept leakage.
- **Labels or evaluation slices only:** the named composites (ICT 2022, unicorn, Silver Bullet,
  CRT, AMD, sweep → CHoCH → return).
- **Do not use `smartmoneyconcepts` as a label source.** Three reports independently found it uses future
  bars: centered swing windows, back-dated BOS/CHoCH, future-scanned `Swept`/`MitigatedIndex`, and
  whole-dataset liquidity tolerance. All three read the source through a summarizing fetch tool, so check
  it line by line before quoting it. Write our own incremental detectors and test that truncating
  the data at any bar gives the same output at that bar as the full run.
- **Hygiene:** stamp every concept at the bar where it becomes knowable (`known_at_bar`). Join only
  completed HTF bars. Detect BSL sweeps on the ask and SSL sweeps on the bid. Measure the spread by
  minute of day from the Dukascopy ticks. Benchmark every result against random-entry/random-zone
  placebos. Report the deflated Sharpe ratio and PBO, and keep an untouched final holdout.
- **Scalping window:** London open through the London/NY overlap, excluding news. Avoid the late-NY/Asia
  hours and the 17:00 NY rollover.

## Open decisions (they change the labels; the user decides)

1. Order-block definition: impulse-N-candle, structure-break-linked, or another rule. (03)
2. Mitigation and breaks: wick-based or close-based? Applies to FVG/OB mitigation and to BOS/CHoCH. (01, 03)
3. Detection prices: mid, or bid/ask by side? (03, 02)
4. Which swing BOS/CHoCH must break, and when CHoCH flips the structure state. (01)
5. Canonical day boundary and timezone, e.g. 17:00 NY close or 00:00 NY. (02, 05)
6. May sweep labels be confirmed with lag N? (02)

## Caveats

- Several citations were seen only as abstracts or search snippets. Each file marks which ones. Re-read
  the primary paper before relying on it.
- The scores are researchers' judgment against the rubric, not measured quantities. The project's own
  placebo-controlled backtests should replace E and F.
