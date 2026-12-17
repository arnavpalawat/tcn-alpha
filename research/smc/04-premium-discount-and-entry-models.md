# 04. Premium/discount and composite entry models

Scope: premium/discount (PD) vs equilibrium, OTE, the PD-array matrix, standard-deviation projections, displacement, the named composite setups (ICT 2022, unicorn, Silver Bullet, CRT, Power of 3/AMD, sweep -> CHoCH -> return to OB/FVG), and SMC's Wyckoff / supply-demand lineage. Scored with `research/smc/RUBRIC.md`: composite = 0.20 P + 0.30 E + 0.25 D + 0.25 F; tiers S >= 4.0, A 3.4-3.99, B 2.8-3.39, C < 2.8. Project context: EURUSD intraday/scalping, Dukascopy tick data, concept-bottleneck network.

## Evidence honesty note (read first)

- **No peer-reviewed study of any ICT-branded concept in this file was found.** The only academic-style ICT papers are (a) an OSF preprint by Agarwal (2023) whose abstract gives no statistics and endorses ICT personally, and (b) a single-author arXiv paper (Taylor, 2026) on NQ futures that I could read in part (details under Power of 3). Everything else is vendor or retail-blog material, labelled as such.
- Evidence for the *atomic mechanisms* (stop clustering, support/resistance, technical-rule decay in FX) is stronger than evidence for the *named models*. Osler's FX order-flow papers are the strongest pieces of evidence I found, and they say nothing about Fibonacci ratios, OB, or FVG specifically.
- Sources I fully opened are linked. Two items were read only partly or not opened and are flagged where used.

## Summary table

| Concept | P | E | D | F | Composite | Tier |
|---|---|---|---|---|---|---|
| Displacement (as entry component) | 5 | 3 | 4 | 4 | 3.90 | A |
| CRT (Candle Range Theory) | 3 | 2 | 4 | 3 | 2.95 | B |
| Wyckoff spring / upthrust (mechanical) | 3 | 2 | 4 | 3 | 2.95 | B |
| Supply/demand zones (Wyckoff-lineage S/R zones) | 4 | 2 | 3 | 3 | 2.90 | B |
| Sweep -> CHoCH -> return to OB/FVG | 5 | 2 | 2 | 3 | 2.85 | B |
| Premium / discount vs 50% equilibrium | 4 | 2 | 4 | 3 | 3.15 | B |
| Power of 3 / AMD | 4 | 2 | 3 | 2 | 2.65 | C |
| Silver Bullet (entry pattern only) | 4 | 1 | 3 | 3 | 2.60 | C |
| OTE (62-79% retracement) | 4 | 1 | 3 | 2 | 2.35 | C |
| ICT 2022 model | 4 | 1 | 2 | 2 | 2.10 | C |
| Standard-deviation projections | 3 | 1 | 3 | 2 | 2.15 | C |
| PD-array matrix / hierarchy | 3 | 1 | 2 | 2 | 1.90 | C |
| Unicorn model | 3 | 1 | 2 | 2 | 1.90 | C |
| Wyckoff accumulation/distribution schematic | 3 | 1 | 1 | 2 | 1.65 | C |

(Premium/discount is listed out of composite order above only to keep the groups readable; its 3.15 puts it second overall after displacement.)

Composite arithmetic, for audit: Displacement 1.0+0.9+1.0+1.0 = 3.90; PD 0.8+0.6+1.0+0.75 = 3.15; CRT 0.6+0.6+1.0+0.75 = 2.95; spring/upthrust 0.6+0.6+1.0+0.75 = 2.95; S/D zones 0.8+0.6+0.75+0.75 = 2.90; sweep-CHoCH-return 1.0+0.6+0.5+0.75 = 2.85; Po3 0.8+0.6+0.75+0.5 = 2.65; Silver Bullet 0.8+0.3+0.75+0.75 = 2.60; OTE 0.8+0.3+0.75+0.5 = 2.35; SD projections 0.6+0.3+0.75+0.5 = 2.15; ICT 2022 0.8+0.3+0.5+0.5 = 2.10; PD-array 0.6+0.3+0.5+0.5 = 1.90; unicorn 0.6+0.3+0.5+0.5 = 1.90; Wyckoff schematic 0.6+0.3+0.25+0.5 = 1.65.

## Shared background evidence used by several entries

1. **Support/resistance in FX is real but narrow.** Osler (NY Fed, 1996-98 data, six dealers' published levels, intraday) found that published support/resistance levels predicted intraday trend interruptions better than arbitrary levels. Exchange rates bounced off published levels 60.8% of the time, which is about 4-6 percentage points more than arbitrary levels depending on the currency; predictive power lasted at least five business days; firms differed markedly. Over 70% of published levels ended in 0, and 96% ended in 0 or 5, i.e. round numbers. Source: [Osler, "Support for Resistance", NY Fed Economic Policy Review](https://www.newyorkfed.org/medialibrary/media/research/epr/00v06n2/0007osle.html) (text read via a PDF extraction of that URL). The same paper mentions 38.2/61.8% Fibonacci retracements and the "50 percent rule" as folk heuristics the firms might use, but it does not test them.
2. **Microstructure mechanism.** Osler (2001) examined about 9,700 stop-loss and take-profit orders at a large dealing bank (USDJPY, GBPUSD, EURUSD, 1999-2000). Requested execution rates cluster at round numbers; take-profit orders tend to reverse trends and stop-loss orders tend to amplify them. Source: [Osler, Staff Report 125](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr125.pdf) (abstract and metadata read; body text was compressed so I rely on the abstract and on a second extraction of the same file). Follow-up: [Osler, Staff Report 150, "Stop-loss orders and price cascades"](https://www.newyorkfed.org/research/staff_reports/sr150.html): trends are unusually fast at stop clusters; the stop-loss response is larger and longer-lived than the take-profit response; most results are significant for hours but not days. This supports "sweeps of obvious levels trigger fast moves" at intraday horizons. It supports **round numbers**, not swing-high/low liquidity per se.
3. **Technical-rule profits in FX decay.** Neely, Weller and Ulrich (FRB St. Louis WP 2006-046, later JFQA 2009; I read the abstract from a local copy of the working paper): excess returns of 1970s-80s rules were genuine, not only data mining, but had disappeared by the early 1990s for filter and moving-average rules; less-studied rules declined but may not have vanished completely; high volatility prevents precise mean estimates. Consistent with an "adaptive markets" view: widely published rules (which SMC now is) get arbitraged. Treat any published-rule edge with prior skepticism.
4. **Intraday FX reversals exist but have specific causes.** Krohn, Mueller and Whelan, [Bank of Canada SWP 2021-48](https://www.bankofcanada.ca/wp-content/uploads/2021/10/swp2021-48.pdf), document systematic USD appreciation before and depreciation after benchmark fixings, attributed to constrained dealer intermediation (only abstract page read). Relevant as an example of a time-specific reversal driven by inventory/hedging flows, not by chart geometry.
5. **Quality bar for backtests.** Most SMC "backtests" online do not report spreads, sample sizes, out-of-sample splits or multiple-testing correction. See the FXNX and MQL5 critiques below.

---

## 1. Premium / discount relative to the 50% equilibrium

**Definition.** Split a dealing range into halves at its midpoint (equilibrium); price above is "premium" (favour shorts), below is "discount" (favour longs). Sources agree on this definition ([LuxAlgo library entry](https://www.luxalgo.com/library/concept/optimal-trade-entry/), which treats it as the parent framework of OTE; also summarised by several educational pages I did not open).

**Causal rule.**
```
range = [L, H] defined by the most recent CONFIRMED swing low L and swing high H
        (swing = fractal with k bars each side; confirmed k bars after the extreme)
        or by rolling N-bar high/low (no swing confirmation lag)
eq = (H + L) / 2
pd_pos = (close - L) / (H - L)          # 0 = discount extreme, 1 = premium extreme
zone = discount if pd_pos < 0.5 else premium
```
Parameters: range-definition method (swing k, or window N, or ATR-scaled), timeframe of the dealing range. Confirmation lag: k bars for swing-based ranges, zero for rolling-window ranges. The range must be re-evaluated only with data up to the current bar; the ICT "dealing range" is otherwise subjective, which is the main free parameter.

**Mechanism.** Two arguments. (a) Mean reversion within a bounded range: if price is trading inside a range, buying low and selling high has positive expectancy by construction, until the range breaks. (b) Execution logic: large participants want to buy cheaper than average and sell dearer than average. This is a rationale, not a measured effect. Strength: weak to moderate, and it is regime-dependent (it fails in trends, where price lives in "premium" for long periods and shorting there loses).

**Evidence.** No ICT-specific test found. Indirect: the Krohn et al. fixings result and Osler's bounce results show some range/level mean reversion intraday in FX; a 1-minute EURUSD mean-reversion paper (Wisniewska, Folia Oeconomica Stetinensia, 2014) surfaced in search but I did not open it and cannot say whether it controls for bid-ask bounce. A direct, controlled test of "long in discount, short in premium vs random side" on the quoted-range position was not found. This is cheap to test on our own data; pd_pos as a continuous feature is a free, low-risk probe.

**Pitfalls.** (1) Range definition dominates the result. (2) Look-ahead if the swing high/low is used before confirmation. (3) In trends the premium/discount label is mostly a restatement of trend direction plus pullback depth. (4) Overlaps OTE (a sub-band), PD arrays, and Fibonacci levels.

**Scores.** P4: asked of nearly every ICT setup as a directional filter. E2: plausible mechanism and indirect FX reversal evidence, no direct test. D4: crisp once range is fixed, but range definition is a real parameter. F3: a continuous pd_pos is a cheap, non-redundant context feature and a natural neuron, but expected signal at M5 is small. Composite 3.15, tier B.

---

## 2. Optimal trade entry (OTE), the 62-79% retracement

**Definition.** After an impulse leg, enter on a pullback to 62-79% (midpoint 70.5%) of the leg; ICT's rounding of the classical Fibonacci 61.8% and 78.6%. Formulas on [LuxAlgo](https://www.luxalgo.com/library/concept/optimal-trade-entry/): bullish `level(p) = H1 - p*(H1-L0)`; it notes that the ratios "have no mechanical force" and that price need not reach the zone, and that the setup is weaker without a prior sweep and structure shift.

**Causal rule.**
```
leg = confirmed swing L0 -> swing H1 (bullish), both confirmed by k-bar fractals or a
      displacement leg (see section 5); H1 is only known k bars after it printed
for each later bar t:
    depth_t = (H1 - low_t) / (H1 - L0)
    in_ote  = 0.62 <= depth_t <= 0.79
    invalid if low_t < L0
```
Parameters: leg definition (the dominant degree of freedom), band edges, whether touch or close inside the band counts. Lag: the leg exists only after the swing high is confirmed (k bars), so the early part of the retracement is invisible.

**Mechanism.** Self-fulfilling attention to Fibonacci levels plus the notion that deep retracements give a better stop distance. For FX, Osler documents that traders and dealers cluster orders at **round numbers** and publish levels; she mentions 38.2/61.8% retracements as something firms may use but does not test them (see shared evidence 1). No documented order clustering at 62-79% ratios. Strength: weak. The better-supported part of the logic is "deeper pullback means a tighter stop for the same target", which is risk geometry, not predictive power.

**Evidence (all weak or negative).**
- A transparent but non-peer-reviewed test on Dukascopy 1-minute bid data, nine USD pairs including EURUSD, Oct 2003 to May 2016, about 40,243 corrections larger than 15%: histograms of correction size show no peaks at Fibonacci levels versus nearby levels; about 83% of corrections lie between 15% and 61.8%; the author concludes the effect is not real. Caveats: visual inspection only, no formal test or p-values, wave-selection judgment calls, site sells indicators. Source: [Forexop, "Fibonacci Retracement: A Myth or Reality?"](https://forexop.com/strategy/fibonacci-fact-or-fiction/). This is the closest test to our data (Dukascopy, EURUSD) but is not rigorous. The underlying wave data is offered on request.
- Search results also surfaced Merrill's 1977 finding (via Wikipedia, a secondary source, not independently verified) that 38/50/62% retracements were no likelier than other values; a student project on Vanguard ETFs finding Fibonacci trading underperformed buy and hold; and a 2022 Financial Innovation paper on energy stocks/crypto whose full conclusions I could not confirm. I did not open these and do not rely on them. I found no large rigorous journal study confirming Fibonacci retracements in FX.
- Vendor test: FXNX (a broker) reports a 50% OB entry; OTE itself was not tested (below, section 11).

**Pitfalls.** Leg selection is the whole game: any retracement ratio can be "found" by choosing legs after the fact. Parameter sensitivity: the 62-79 band is 17% wide, so it contains roughly a third of non-shallow retracements by chance. Look-ahead if the leg end is taken before confirmation. Heavy overlap with PD (OTE is the deep-discount sub-band), OB and FVG (ICT says confluence of OTE with an FVG/OB is the real signal).

**Scores.** P4: very widely taught as the entry refinement. E1: only a negative blog-grade test and no positive study. D3: precise formula but leg definition is subjective and confirmation lags. F2: at M5 scalping the ratio band adds little beyond a continuous retracement-depth feature, and the feature is redundant with pd_pos. Composite 2.35, tier C. Suggested handling: expose raw `retracement_depth` as a continuous feature rather than a binary OTE neuron, so the network can learn whether any band matters.

---

## 3. PD-array matrix / hierarchy

**Definition.** ICT's ranked list of "arrays" (premium: OB, breaker, FVG, rejection block, old high; discount: the mirror) where price is expected to react, ordered by claimed priority; trade from discount arrays to premium arrays and between arrays in a defined order.

**Causal rule.** There is no canonical machine rule. A defensible operationalisation: maintain a set of currently valid zones (OB, FVG, breaker, swing level) each tagged with its pd_pos; define `priority = f(type, age, timeframe, pd_pos)`; label the nearest unmitigated zone on the trade side. Parameters: the type-ranking, which differs between ICT's own presentations and educators; timeframe nesting. Lag: that of each component.

**Mechanism.** A hierarchy asserts that some zone types are more reliable than others. Nothing in order-flow or microstructure research supplies that ordering; the ranking is essentially an assertion. Strength: very weak as a ranking, though the idea of confluence (several zones coinciding) is reasonable.

**Evidence.** None found. The only vaguely relevant datum is the vendor claim that an OB works only with an adjacent FVG/displacement (below), which, if true, would make "displacement + FVG" the dominant factor rather than a zone ranking.

**Pitfalls.** Not a single concept but a lookup table; any ordering we hard-code is unvalidated and would leak our priors into the labels. Overlaps every zone concept.

**Scores.** P3: commonly cited but not used as a strict ranking by most traders. E1: no evidence. D2: ordering is arbitrary and unspecified. F2: better learned (as per-zone-type reaction statistics) than hard-coded. Composite 1.90, tier C.

---

## 4. Standard-deviation projections for targets

**Definition.** Measure a reference range (often the manipulation leg, an Asian range, or the leg of the setup) and project 1x, 2x, 2.5x, 4x multiples of its height beyond the breakout point as profit targets.

**Causal rule.**
```
ref = [L, H] from a confirmed range or leg;  h = H - L
bull target_n = H + n * h       n in {1, 2, 2.5, 4} (ICT typical values)
```
Parameters: reference range definition and multiples n (ICT's "standard deviation" is not a statistical SD; it is a multiple of range height). Lag: that of the reference range.

**Mechanism.** Measured-move logic: breakout distance scales with the prior range height (a classical chart-pattern heuristic) and volatility scales with ATR. A multiple of range height is a volatility-scaled target in disguise.

**Evidence.** None specific. Lo, Mamaysky and Wang (Journal of Finance 2000) find some technical patterns carry incremental information on US stocks using kernel-regression pattern detection, but that is not about projections and I only saw an abstract-level summary in search results (page not opened). The ICT usage is not a statistical SD, so no literature on actual SD bands applies directly.

**Pitfalls.** Free parameters (n and reference), survivorship in educators' chart examples, and overlap with ATR-based take-profits. As a *label*, the best thing to learn is "distance to next liquidity pool normalized by ATR", which is cleaner than the n-multiples.

**Scores.** P3: used by ICT followers for targets, not for entry decisions. E1: no evidence. D3: formula crisp, reference arbitrary. F2: targets are exit logic; project scope focuses on entry features, and ATR-normalised distance covers it. Composite 2.15, tier C.

---

## 5. Displacement (as an entry-model component)

**Definition.** A strong, impulsive, one-directional move (large-bodied candle(s)) that breaks structure and typically leaves an FVG; used as the confirmation that the "smart money" has committed.

**Causal rule.**
```
body_t = |close_t - open_t|
disp_up_t = (close_t > open_t)
            and body_t >= a * ATR(n)_{t-1}                 # e.g. a in [1.5, 2.5], n = 14
            and (close_t - low_t) / (high_t - low_t) >= 0.7 # closes near the high
            and (optionally) leaves an FVG: low_{t+1} > high_{t-1} (confirmed at t+1)
```
Alternative multi-bar form: net move over m bars >= b * ATR with a high share of same-direction bars. Parameters: a, n, close-location threshold, whether an FVG is required (adds a 1-bar lag), m. Confirmation lag: 0 bars (bar close) or 1 bar if FVG required. No repainting when computed on closed bars.

**Mechanism.** Strongest of the group. (1) Volatility clustering and short-horizon momentum after large intraday moves are well documented stylised facts, and order-flow shocks in FX carry information and persistence. (2) Osler's stop-loss cascade result: moves through stop clusters are unusually fast and self-reinforcing for hours ([sr150](https://www.newyorkfed.org/research/staff_reports/sr150.html)), which is exactly a displacement after a sweep. (3) Practically, any entry model needs a measurable "impulse" and ATR-normalised impulse is the cleanest one.

**Evidence.** No ICT-labelled test. Supporting indirect evidence: the Osler cascade result (hours, not days); the FXNX broker article claims an order block only works when accompanied by displacement and an FVG (isolated OBs had about 43% rebound rate; sample size and costs undisclosed; see section 11). Treat the second as anecdotal. Counter-evidence: Neely et al. show that simple momentum-style FX rules lost their edge since the early 1990s, so persistence after a displacement candle should be tested on our own data at M1-M15 and net of spread.

**Pitfalls.** Threshold sensitivity and regime dependence (news bars are displacement too: sort them with a calendar flag). On bid/ask tick data, compute on mid but evaluate with bid/ask, as spread widening produces fake large bodies near rollover. Overlaps BOS/CHoCH (displacement is the usual "valid" break), FVG (a by-product) and volatility features.

**Scores.** P5: the word appears in nearly every ICT entry model as the quality filter. E3: strong mechanism and indirect FX evidence, no direct reproducible test. D4: parameter-light (a, n) and fully causal on closed bars. F4: high-signal, non-redundant with level/zone features, and cheap to supervise. Composite 3.90, tier A (just below S).

---

## 6. ICT 2022 model

**Definition (as taught).** Within a session window: (1) price takes liquidity on one side (sweep of a prior high/low or session range), (2) displacement through a short-term structure, creating a market structure shift (MSS) and FVG, (3) price retraces into the FVG/OTE, (4) enter with stop beyond the sweep and target the opposite liquidity.

**Built from atoms.** Liquidity sweep -> displacement -> MSS/CHoCH -> FVG (+OTE/PD) -> entry on retrace -> opposite-liquidity target. It is the same skeleton as the generic "sweep -> CHoCH -> return" (section 11) with a time window and an FVG requirement.

**Causal rule.**
```
1. sweep: high_t > max(session or swing highs, confirmed) and close back below (bear case)
2. within W bars: displacement down (section 5) with close below the last confirmed swing low  # MSS
3. FVG created by that displacement (confirmed 1 bar after the displacement)
4. entry: limit at FVG edge / 50% (or in OTE 62-79% of the displacement leg) on first retrace,
          invalid if price closes above the sweep extreme
5. stop = sweep extreme + buffer;  target = opposite liquidity (prior low / session extreme)
```
Parameters: sweep reference set, W, a/n for displacement, FVG vs OTE entry, buffer, time window. Lag: swing confirmation (k bars) plus 1 bar for the FVG. The multi-stage chain multiplies the number of free parameters.

**Mechanism.** Stop-run then reversal: Osler shows stop clusters at obvious levels (round numbers, published S/R) and that stops propagate trends; the "sweep" then reversal is a plausible exhaustion of one-sided flow. Strength: moderate for the sweep stage, weak for the later stages (MSS, FVG, OTE).

**Evidence.** No reproducible backtest found. Marketing and retail only. The FXNX piece (below, section 11) reports 42.3% win rate with blind liquidity-sweep limit entries vs 58.7% with 5-minute sweep confirmation, with no sample size, dates, costs or significance tests, from a broker with an obvious interest.

**Pitfalls.** Overfit by construction (each stage has parameters and the setup's validity is judged in hindsight). Multiple-hypothesis problem: educators show survivor examples. Overlaps sections 5, 12, FVG, CHoCH, liquidity sweep atoms.

**Scores.** P4: widely taught as a flagship. E1: no independent evidence. D2: chain of subjective stages with lags. F2: as a single neuron it is a redundant composite; as a *label for a downstream head* it is usable. Composite 2.10, tier C.

---

## 7. Unicorn model

**Definition.** A breaker block that overlaps an FVG; the overlap zone is the entry area, usually after a sweep and MSS.

**Built from atoms.** Order block (failed -> breaker), FVG, intersection of the two price intervals, plus the same sweep/MSS preconditions as ICT 2022.

**Causal rule.**
```
breaker = former OB (last opposite candle before displacement) that was later closed through
fvg     = 3-candle gap created by the displacement leg
unicorn = breaker_zone ∩ fvg_zone  non-empty        # entry = overlap interval
confirmed at: later of breaker confirmation and FVG confirmation (>= 1 bar after displacement)
```
Parameters: OB definition (which candle, body or wick), breaker criterion, minimum overlap. Lag: breaker confirmation needs a later closure through the OB.

**Mechanism.** Confluence: two noisy zone detectors agreeing is more selective, but they are not independent (both sit at the displacement origin), so the confluence gain is smaller than it looks. Strength: weak.

**Evidence.** None found. By analogy, FXNX reports isolated OBs rebound about 43% of the time and improve with an adjacent FVG (anecdotal, undisclosed sample); this is the nearest datum and is vendor-sourced.

**Pitfalls.** Tiny sample: the overlap condition is rare, so there are few labelled events per year at M15/M5; overlap with OB/FVG/breaker labels; high dependence on the OB definition.

**Scores.** P3: popular among ICT retail followers, not core. E1: none. D2: depends on two ambiguous zone definitions. F2: rare, redundant with its parts. Composite 1.90, tier C.

---

## 8. Silver Bullet (entry pattern only)

**Definition.** A fixed-window FVG entry (ICT windows commonly cited: 03:00-04:00, 10:00-11:00, 14:00-15:00 New York time) targeting the next liquidity level; here evaluated only as the pattern "within the window, after a sweep/displacement, enter at the first FVG against the move".

**Built from atoms.** Time window (covered elsewhere), prior-liquidity sweep, displacement, FVG, target = opposing liquidity.

**Causal rule.**
```
inside window W:
  displacement toward level X (section 5) leaves FVG f (confirmed 1 bar later)
  bias = direction toward nearest unswept liquidity
  entry = retrace into f in the bias direction; stop beyond f / sweep; target = X' (opposite liquidity)
```
Parameters: window times and time zone/DST handling, FVG minimum size (e.g. vs ATR), RR or target rule. Lag: 1 bar (FVG). The TradingView "ICT Silver Bullet Backtest" script exists but I did not open it or verify its numbers.

**Mechanism.** Time-of-day effects (volatility and liquidity concentrated around the London and NY opens) are real and documented; the specific one-hour windows are asserted by ICT. The FVG part is a displacement byproduct. Strength: moderate for the time effect, weak for the specific entry.

**Evidence.** No credible independent backtest. Vendor claim (FXNX): killzone and higher-timeframe filters raise win rate from 41.2% to 58.4% on EURUSD and give +0.64R vs -0.22R expectancy outside filters, with no sample size, spread assumptions or out-of-sample data, and with internal inconsistencies (1-pip vs 8-15 pip stop; win-rate range stated two ways). Treat as marketing.

**Pitfalls.** DST handling; the window is a time filter, which is a feature the model can get from timestamps without a dedicated neuron; heavy overlap with FVG, displacement and session concepts.

**Scores.** P4: very visible in ICT content. E1: no credible test. D3: causal and crisp but window/time-zone conventions vary. F3: gives a named, timed setup label useful for evaluation slices; low value as a separate neuron. Composite 2.60, tier C.

---

## 9. Candle Range Theory (CRT)

**Definition.** A three-candle model on a higher timeframe: candle 1 sets a range; candle 2 trades beyond one side (sweep) then closes back inside; candle 3 expands toward the other side of candle 1. Definition per [Quantum Algo's CRT guide](https://www.quantum-algo.com/blog/guides/candle-range-theory-crt/) (an educational/commercial page): enter on a lower-timeframe shift back inside, stop beyond candle 2's wick, partial at candle 1's midpoint, target the opposite side. Timeframe pairs: 4H/15M (most common), 1H/5M, Daily/1H, Weekly/4H.

**Built from atoms.** Previous-candle high/low as liquidity, sweep (wick), close-back-inside (a failed breakout), 50% midpoint, MSS on the lower timeframe.

**Causal rule.**
```
C1 = candle[t-1] on HTF with (H1, L1, M1 = (H1+L1)/2)
at the close of C2 (bar t):
  bear CRT: high_t > H1 and close_t < H1 and close_t > L1     (bull: mirror with L1)
  # fully determined at the HTF close of C2; no look-ahead
target (label): did C3 touch M1 / L1 before taking out high_t?
entry refinement (optional): LTF MSS back inside C1 range
```
Parameters: HTF choice, minimum sweep depth (the guide cites about 40% as a rule of thumb, unverified), whether inside bars are allowed, which candle open times count. Lag: 0 HTF bars for C2 classification (known at its close), but the entry occurs deep in C3.

**Mechanism.** A failed breakout of the prior bar's range, followed by reversion across it: false-breakout reversal (stop-run exhaustion, Osler-style) plus a midpoint magnet. Mechanism strength: moderate for the false-breakout part. Simple and mechanical, which makes it unusually testable.

**Evidence.** No CRT-specific statistics found. The Quantum Algo page offers none for CRT (a "75% public win rate" appears in an unrelated promotional block, with no sample or definition). Closest tests are for Power of 3 (section 10) and show roughly coin-flip daily direction on gold. A direct out-of-sample test of "close-back-inside failed breakout of previous HTF candle, hits midpoint before sweep extreme" costs almost nothing on our data and would settle it.

**Pitfalls.** Inside-bar/outside-bar variants change results; HTF candle open times (session alignment) affect results; overlaps Power of 3 (same idea at candle scale), liquidity sweep, and "turtle soup" false-breakout rules.

**Scores.** P3: a recent, trendy ICT/social-media model. E2: plausible false-breakout mechanism but no test. D4: crisp, fully causal at candle close, few parameters. F3: easy to label and test on EURUSD H1/H4 -> M5/M15; as a neuron it overlaps sweep. Composite 2.95, tier B.

---

## 10. Power of 3 / AMD (accumulation, manipulation, distribution)

**Definition.** Each period (day, session, candle) consists of accumulation (range), manipulation (false move against the true direction, "Judas swing"), then distribution (true move). Daily form: Asian range accumulates, London manipulates, New York distributes.

**Built from atoms.** Session range, sweep/false breakout, displacement, opposite-liquidity target. CRT is the same idea at candle scale.

**Causal rule.**
```
Asia range [A_lo, A_hi] fixed at the end of the accumulation window (e.g. 20:00-00:00 ET)
manipulation: London window breaks one side (high > A_hi or low < A_lo) and
              price re-enters the range (confirmed at the re-entry close)
bias: opposite side of the sweep; entry on LTF MSS; target other side of Asia range / daily extreme
```
Parameters: session boundaries and DST, breach threshold, re-entry criterion. Lag: determined only after London's breach and re-entry, i.e. late in the very session the model is meant to trade.

**Mechanism.** Reasonable parts: ranges accumulate stops at both ends (Osler), and session transitions concentrate volatility. Unproven part: that the first break of the range is systematically false. Strength: moderate for stop clustering, weak for the direction claim.

**Evidence (negative or inconclusive).**
- [Taylor, "Evaluating the Predictive Validity of ICT's AMD Model on CME E-Mini NASDAQ-100 Futures" (arXiv, July 2026)](https://arxiv.org/pdf/2610.35887): 15-minute NQ data, Jan 2022-Jul 2026, N = 484 manipulation-signal days, chi-square tests with Benjamini-Hochberg correction, code on GitHub (I did not open the repository). The signal fires on 44% of days; 57% of valid signals see full target delivery before the 09:40 entry window opens; within this operationalisation "no directional information beyond the daily trend regime was observed": signal correct 62-71% when aligned with the trend, only 25-30% when against it. The strict entry strategy produced only six valid trades. Single-author, unreviewed preprint on index futures, not FX, but the most rigorous ICT-specific test I found, and it is negative for the standalone claim.
- [MQL5 blog post, Karakanchev](https://www.mql5.com/en/blogs/post/778873): XAUUSD hourly Dukascopy data 2008-2026, 4,841 days, Judas swing played out as predicted on 50.0% of days vs a 50.3% baseline for an up day; average move about +/-0.03%. Author sells EAs and indicators, reports no costs or significance tests, and highlights a 54% continuation variant that is one of several tested. Roughly a coin flip.
- [Agarwal, OSF preprint 2023, via RePEc](https://ideas.repec.org/p/osf/osfxxx/7yw86.html): 14 forex pairs, 21 years, claims validity, but the abstract gives no methods or numbers and the author states acceptance of Huddleston as a mentor. I could not read the full text; do not rely on it.

**Pitfalls.** Time-zone/DST errors; the manipulation label is only known late; "Judas swing" definitions vary; the result is dominated by trend regime (Taylor); overlap with CRT, session, sweep.

**Scores.** P4: central ICT narrative. E2: mechanism plausible, tests are flat or conditional on trend. D3: definable with session conventions, with a late-confirmed label. F2: late in session and redundant with sweep + trend context. Composite 2.65, tier C.

---

## 11. Sweep -> CHoCH -> return to OB/FVG (the classic SMC sequence)

**Definition.** Price takes liquidity (sweeps a swing high/low or equal highs/lows), then breaks the opposite short-term structure (CHoCH/MSS, ideally with displacement), then retraces to an OB or FVG formed by the break, which is the entry; stop beyond the sweep, target opposite liquidity.

**Built from atoms.** Liquidity sweep, CHoCH/MSS, displacement, OB, FVG, optional OTE/PD filter (enter only from discount for longs). This is the generic skeleton that the ICT 2022 model and the unicorn specialise.

**Causal rule.**
```
state machine, evaluated bar by bar on closed bars
S0 idle -> S1 sweep: high_t > last confirmed swing high (bear) and close back inside
S1 -> S2 CHoCH: within W bars, close below the last confirmed swing low (using swing points
          confirmed BEFORE the break) ; displacement optional
S2 -> S3 zone: bearish OB (last up-candle before the break leg) and/or FVG of the break leg
S3 -> S4 entry: price retraces into the zone within T bars; fail if close above sweep high
labels: S4 reached, then outcome (target before stop)
```
Parameters: swing k, W, T, displacement threshold, OB/FVG definition, whether PD filter applies. Total lag: k bars for swings plus 1 bar for FVG plus the time to retrace; the zone is only known after CHoCH.

**Mechanism.** Stop-run then reversal. Osler gives the best available order-flow support for the first stage: stop-loss orders cluster at identifiable levels, and executing them accelerates the move ([sr125](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr125.pdf), [sr150](https://www.newyorkfed.org/research/staff_reports/sr150.html)); take-profit orders at levels tend to reverse trends. The causal chain from "stops executed" to "price reverses and returns to a specific candle" is not supported by research; each added stage (CHoCH, zone return) is an empirical claim with no direct test.

**Evidence.** Mostly vendor material. [FXNX (a broker), "Les Smart Money Concepts fonctionnent-ils ?"](https://fxnx.com/fr/blog/smart-money-concepts-fonctionnent-ils-preuves-du-backtest): Python mechanical backtest, EURUSD/GBPUSD/USDJPY, "several years" (no dates), M15 BOS + OB with imbalance + 50% limit entry; raw SMC win rates 38-48%; isolated OB limits failed 56.9% of the time; 64.8% of M15 EURUSD imbalances were revisited within 48h ("revisited" undefined); blind liquidity-sweep limit entry 42.3% win, 1:3.0 RR; with 5-minute confirmation 58.7%, 1:2.4 RR; killzone/HTF filter 41.2% to 58.4%. Not disclosed: sample sizes, dates, costs, out-of-sample test, code. Internal inconsistencies and an explicit sign-up call to action; the page does not test OTE or premium/discount. Weight as anecdote. It is consistent with one useful claim: unconfirmed blind entries at zones lose, and confirmation helps, which is what any mean-reversion-after-stop-run logic would predict.
Also surfaced: Dev.to and Backtrex posts reporting 50-65% win rates and profit factors 1.1-1.6, with the Dev.to author admitting dozens of discarded variants (a data-mining flag). I did not open these pages and use them only to note that positive vendor results come with weak methodology.

**Pitfalls.** Repainting is the main risk: swing highs/lows used for the "last swing" and CHoCH must be confirmed swings (k bars late). Tick/bar construction: sweep of a high on bid vs ask changes results by a spread. Overfitting: every stage has parameters. Overlap with all atoms. As a path-dependent state machine it needs careful alignment of labels with the decision timestamp.

**Scores.** P5: the backbone of SMC practice. E2: strong mechanism for stage 1, no independent test of the chain; vendor numbers are anecdotal. D2: many parameters and lagged confirmations, though implementable. F3: valuable as a *label/setup definition* to condition other outputs; poor as a single hidden neuron. Composite 2.85, tier B (borderline, F and E uncertain).

---

## 12. SMC lineage: Wyckoff accumulation/distribution

### 12a. Wyckoff accumulation/distribution schematic

**Definition.** Wyckoff's model of a trading range preceded by a decline (accumulation) or advance (distribution) with named phases and events: preliminary support, selling climax, automatic rally, secondary test, spring, sign of strength, last point of support, and mirrored events for distribution.

**Causal rule.** No agreed algorithm. Any implementation (rolling range, volume-climax detection, ordered event sequence) embodies the implementer's choices; phases are labelled with hindsight.

**Mechanism.** Composite operators absorb supply in a range, then mark up. Relies on volume for the story; spot FX has no centralised volume (tick volume is a proxy); the claim that a single operator accumulates in a liquid, mostly dealer-intermediated market like EURUSD is not credible.

**Evidence.** Sparse academic testing. Search found a forward-test paper by Pruden and Belletante on Scribd (partial text, results not visible, I did not open it), and one blog review calling the literature "remarkably sparse" and the method unfalsifiable because failed phases are relabelled (I did not open that page; the 404 on its URL means I cannot cite it). I found no peer-reviewed validation of Wyckoff phases. Mechanical event tests: see 12b.

**Pitfalls.** Hindsight labelling; discretionary phase reading cannot be backtested faithfully; heavy overlap with range, sweep, spring and PD.

**Scores.** P3: acknowledged ancestor, but few SMC traders trade the full schematic. E1: no credible tests. D1: discretionary. F2: only its pieces are usable. Composite 1.65, tier C.

### 12b. Spring / upthrust (mechanical)

**Definition.** Spring: a brief poke below the range low that closes back inside, followed by a rally. Upthrust: the mirror above the range high. It is the same event as a liquidity sweep of range extremes, and the same event that CRT and the sweep stage of ICT 2022 trade.

**Causal rule** (as in the tested configuration, [MQL5 post](https://www.mql5.com/en/blogs/post/782618)):
```
range = high/low of last N bars (N in {20, 40, 80}), width <= 4/6/10 ATR, roughly flat
spring at bar t: low_t < range_low  and  (range_low - low_t) <= 0.5 or 1.0 ATR  and  close_t > range_low
entry: next bar open (at ask);  stop beyond the poke (>= 0.3 ATR);  target opposite side of range or 2R
time exit: after N bars
```
Lag: 0 bars (bar close); no look-ahead.

**Mechanism.** False-breakout reversal after stop-run (Osler), plus mean reversion within a range. Moderate in principle; weak when the market is trending (failed breakouts continue).

**Evidence (one retail, negative-leaning study).** [MQL5 blog, XAUUSD, 2010-2026](https://www.mql5.com/en/blogs/post/782618): 324 rule variants, parameters chosen on 2010-2017 and checked on 2018-2026 with spread paid. On H1 and H4 the median out-of-sample result was -0.07R per trade; only 50 of 161 variants with enough trades were positive; the best in-sample H4 setting made +0.23R then -0.27R out of sample; volume filters made it slightly worse; D1 had about 3 trades per year. The author says gold trends so failed breakouts continue, tests the mechanical spring only, sells MQL5 tools, and used one train/test split. Gold, not EURUSD; not peer-reviewed. It is nonetheless more careful than most SMC material and shows what a null result looks like.

**Pitfalls.** The range-flatness condition drives sample size; regime filter is crucial; costs matter (EURUSD spread is small but M1/M5 targets are small too).

**Scores.** P3: heavily used in SMC as "sweep and reclaim", under other names. E2: mechanism plausible, only test is negative on gold. D4: crisp, parameter-light, causal at close. F3: usable as a labelled sweep-reclaim neuron and for EURUSD it is cheap to test. Composite 2.95, tier B.

### 12c. Supply/demand zones

**Definition.** Areas of price where a sharp departure began (last base before an impulse) and where price is expected to react on return; the direct ancestor of order blocks (an OB is a supply/demand base with an ICT story).

**Causal rule.**
```
base = consolidation of 1-3 candles with small bodies before an impulse leg
impulse = displacement (section 5) of >= a*ATR within m bars
zone = [base low, base high] (or body only), created when the impulse is confirmed
fresh = zone not yet revisited; invalid once closed through
```
Parameters: base size, impulse threshold, zone edges (wick vs body), freshness rule, zone expiry. Lag: 1 to m bars after the base.

**Mechanism.** Unfilled institutional orders left behind at the base; price returns to "fill" them. Real in the sense that resting limit orders persist and clusters at levels are documented (Osler, round numbers). That the specific base-candle region holds resting orders that influence future price is an inference, not a documented fact.

**Evidence.** Indirect only: Osler (shared evidence 1 and 2) shows that published levels predicted bounces 60.8% of the time vs roughly 56% for arbitrary levels in 1996-98 FX, and that orders cluster at round numbers; Neely et al. show such rule edges decay. FXNX claims 64.8% of M15 EURUSD imbalances were revisited, and that isolated OB bounces were only about 43% (vendor, anecdotal). No test of fresh vs used zones found.

**Pitfalls.** Zone-edge choice, freshness rule, and expiry are decisive; look-ahead if the "impulse" is chosen after seeing the outcome; large overlap with OB, FVG, supply/demand, mitigation.

**Scores.** P4: foundational to SMC and to supply/demand traders. E2: mechanism and indirect FX bounce evidence, no test of zones. D3: definable but parameter-heavy. F3: the generic zone-reaction label is useful, but most value is in OB/FVG specifics covered in other files. Composite 2.90, tier B.

### 12d. Does SMC add anything beyond Wyckoff and supply/demand?

Mostly renaming plus two real additions, neither validated.
- **Renamings.** Accumulation -> range; spring -> liquidity sweep/Judas swing; upthrust -> sweep of highs; automatic rally/sign of strength -> displacement + BOS; last point of support -> OB/FVG retest; supply/demand base -> order block. Power of 3 is a compact rebadging of Wyckoff's range -> false break -> markup cycle on a session clock.
- **Genuine additions.** (1) Explicit machine-friendly, price-only definitions (FVG as a 3-candle gap; MSS/CHoCH as a close through a confirmed swing; sweep as wick-beyond-close-inside) that make the claims testable and, unlike Wyckoff's volume-based story, do not require volume, which is a real advantage in spot FX. (2) A time-of-day overlay (sessions/killzones) matching documented intraday seasonality in FX liquidity and volatility.
- **Evidence for "adds value".** None found. The only independent comparisons (Taylor on NQ, Karakanchev on gold, the MQL5 spring test) are flat or negative for the standalone claims, and the vendor claims are not reproducible.
- **Evidence-weighted view.** What survives is the microstructure core (stop clusters at obvious levels, fast moves through them, short-horizon reversals at specific times). That core predates SMC (Osler, 2000-2002), and the branding contributes definitions rather than edge. Because SMC is now widely published, assume the Neely/Ulrich/Weller decay dynamic applies: crowding may erode any edge in the most popular patterns.

---

## Cross-cutting pitfalls for this scope

1. **Free-parameter stacking.** Composite models (ICT 2022, unicorn, Silver Bullet) multiply parameters across stages; with tens of thousands of M5 bars per year but only dozens of qualifying events, backtests will be dominated by noise and selection. Any positive result needs a pre-specified rule, costs on bid/ask, and out-of-sample plus multiple-testing correction.
2. **Confirmation lag and repainting.** Swings need k bars to confirm; zones created from the displacement exist only after it ends; the entry label must be assigned at the entry bar, never at the earlier "setup" bar.
3. **Regime dependence.** Taylor (NQ) and the gold spring test both find that results depend on trend regime; mean-reversion models (PD, spring, CRT) and momentum models (displacement continuation) pull in opposite directions in the same state.
4. **Conflict of interest.** Nearly every pro-SMC number in the public record comes from brokers, signal sellers or tool vendors.
5. **Fibonacci specifically.** The strongest honest summary: no credible evidence that ratio-specific levels matter; level-specific effects, where found (Osler), come from round numbers and published S/R.

---

## Implications for the concept-bottleneck model

1. **Primary neurons (supervised, atomic and parameter-light):** displacement (ATR-normalised, section 5), swing/structure state, liquidity sweep with close-back-inside (covers spring, upthrust, CRT candle 2, and the sweep stage of ICT 2022, so one neuron should serve all four), FVG presence/size, and continuous `pd_pos` and `retracement_depth` features. These are crisp, causal and shared across composites.
2. **Composites as labels or evaluation slices, not neurons.** ICT 2022, unicorn, Silver Bullet, CRT, AMD and sweep -> CHoCH -> return are conjunctions or ordered sequences of the atoms above. Making each one a neuron duplicates information (strong collinearity with the atoms), invites the network to memorise rare events (few labelled examples), and bakes unvalidated educator rules into the bottleneck. Recommended use: compute them with rule-based state machines, log whether each fired, and (a) use them as *evaluation slices* to test whether the model's profitability concentrates in any named setup, and (b) optionally add as auxiliary heads supervised on setup outcome to give the model sequence-level context. If kept as inputs, add as a few low-capacity binary features with dropout, so the network must justify them.
3. **Continuous over binary.** Prefer `pd_pos`, `retracement_depth`, `distance_to_midpoint_in_ATR`, `displacement_strength` over OTE/premium/discount bins. The network can discover whether 62-79% or 50% matter; the only available evidence says ratio-specific effects are unproven.
4. **Path-dependent sequences need their own timing.** For sweep -> CHoCH -> return, supervise intermediate states (sweep occurred, CHoCH occurred, zone formed, retrace into zone) as separate time-stamped labels, each assigned at the bar where it becomes knowable, to avoid leakage.
5. **Lineage concepts.** Skip the Wyckoff schematic as a neuron (not definable). Spring/upthrust and supply/demand collapse into sweep and zone neurons, which keeps the concept set small.
6. **Priority tests that are cheap and decisive** (not run here, only suggested): (a) conditional hit rate of CRT-style "failed breakout of previous H1/H4 candle close-back-inside -> midpoint reached first"; (b) forward return and hit rate by `pd_pos` decile for matched swings; (c) retracement-depth histogram on Dukascopy EURUSD to check the Forexop null on our own data with a proper test; (d) displacement continuation net of bid/ask at M1-M15; (e) the AMD claim on EURUSD with the same BH correction Taylor used.
7. **Prior on expected edge.** Given the evidence base, assume any single named model has near-zero standalone edge net of costs and treat the network's value as coming from the combination of atomic features plus regime and time context, evaluated with walk-forward splits.

## Sources actually opened

- Osler, Support for Resistance (NY Fed EPR): https://www.newyorkfed.org/medialibrary/media/research/epr/00v06n2/0007osle.html
- Osler, Staff Report 125: https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr125.pdf (abstract/metadata and extraction)
- Osler, Staff Report 150: https://www.newyorkfed.org/research/staff_reports/sr150.html
- Krohn, Mueller, Whelan, Bank of Canada SWP 2021-48: https://www.bankofcanada.ca/wp-content/uploads/2021/10/swp2021-48.pdf
- Taylor, AMD on NQ (arXiv): https://arxiv.org/pdf/2610.35887
- Karakanchev, Power of Three on gold (MQL5): https://www.mql5.com/en/blogs/post/778873
- Wyckoff spring/upthrust test (MQL5): https://www.mql5.com/en/blogs/post/782618
- Agarwal OSF preprint listing (RePEc): https://ideas.repec.org/p/osf/osfxxx/7yw86.html
- Forexop Fibonacci test: https://forexop.com/strategy/fibonacci-fact-or-fiction/
- FXNX SMC backtest (vendor): https://fxnx.com/fr/blog/smart-money-concepts-fonctionnent-ils-preuves-du-backtest
- LuxAlgo OTE / premium-discount entry: https://www.luxalgo.com/library/concept/optimal-trade-entry/
- Quantum Algo CRT guide (vendor/education): https://www.quantum-algo.com/blog/guides/candle-range-theory-crt/
- Neely, Weller, Ulrich (FRB St. Louis WP 2006-046): read the abstract from a local copy retrieved during the session, but I did not independently open the URL; cite by title, not link.
- Not opened, mentioned only as leads: Lo, Mamaysky and Wang (J. Finance 2000, NBER w7613), Pruden and Belletante forward test (Scribd), Wisniewska 2014 EURUSD mean reversion, Merrill 1977 via Wikipedia, Financial Innovation 2022 energy-stock Fibonacci paper, HKUST student Fibonacci project.
