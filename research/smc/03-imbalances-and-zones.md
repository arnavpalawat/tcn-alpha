# 03 — Imbalances and PD-array zones

Scope: FVG / imbalance, size filters, fill states, consequent encroachment (CE), IFVG, BPR, volume imbalance, order blocks (definitions and filters), mitigation, breaker / mitigation / rejection / propulsion blocks, and how "fill rate" / "respect rate" has been measured.
Scoring follows `RUBRIC.md`: composite = 0.20 P + 0.30 E + 0.25 D + 0.25 F; tiers S >= 4.0, A 3.4-3.99, B 2.8-3.39, C < 2.8.

Pages opened for this note (all others are not cited):
- smartmoneyconcepts package README: https://github.com/joshyattridge/smart-money-concepts
- smartmoneyconcepts source `smc.py`: https://raw.githubusercontent.com/joshyattridge/smart-money-concepts/master/smartmoneyconcepts/smc.py (read through a summarizing fetch tool; the line-level claims below, including the suspected bug, were not independently re-run and should be verified against the source)
- LuxAlgo Fair Value Gap: https://www.tradingview.com/script/jWY4Uiez/
- LuxAlgo-style HTF BPR script: https://www.tradingview.com/script/9Ylk05RI-HTF-BPR-Balanced-Price-Range/
- Forex Tester FVG backtest (vendor): https://forextester.com/blog/fair-value-gap-backtest/
- algolego OB placebo study (TradingView): https://www.tradingview.com/script/yFmy3VBi-Order-Block-OB-Statistics-Real-Win-Rate-vs-Random-Levels/
- algolego FVG placebo study (TradingView): https://de.tradingview.com/script/Kbq3WncE-Fair-Value-Gap-FVG-Statistics-with-Placebo-Control/
- MQL5 blog, 11 zone methods on 28 FX pairs: https://www.mql5.com/en/blogs/post/783344
- Janse van Rensburg and Van Zyl (2025), weekend gaps, JRFM: https://ideas.repec.org/a/gam/jjrfmx/v18y2025i3p132-d1604237.html
- TradingView IFVG ideas page: https://tradingview.com/ideas/ifvg

## Evidence quality: read this first

There is **no peer-reviewed study of SMC FVGs or order blocks**. Every quantitative source found is a vendor page, a TradingView script author, or a blog. All are unreviewed, and I could not verify their data. They are, however, the only sources that use the right test design (a matched null), and they agree with each other: **no edge over matched random zones.** The one academic paper found (weekend gaps in index futures, a different phenomenon from intraday 3-candle FVGs) also finds no reliable gap-closing bias.

The base-rate problem dominates. The Forex Tester study reports that 94.9% of EURUSD H1 FVGs were touched within 30 days, which sounds impressive. Its own control levels (same time, direction and size, placed at the third candle's close) were touched at 86.4%, against 81.9% for the real gaps (separate matched-pair test, n=581). So a high "fill rate" is mostly the statistical fact that price revisits nearby levels.

## Summary table

| Concept | P | E | D | F | Composite | Tier |
|---|---|---|---|---|---|---|
| FVG (3-candle imbalance) | 5 | 2 | 5 | 3 | 3.60 | A |
| FVG minimum-size filter (ATR fraction / spread multiple) | 3 | 3 | 4 | 4 | 3.50 | A |
| FVG fill / mitigation state | 4 | 2 | 5 | 4 | 3.65 | A |
| Consequent encroachment (FVG 50%) | 4 | 1 | 5 | 2 | 2.85 | B |
| Inversion FVG (IFVG) | 3 | 1 | 3 | 2 | 2.15 | C |
| Balanced price range (BPR) | 2 | 1 | 3 | 2 | 1.95 | C |
| Volume imbalance | 2 | 1 | 4 | 1 | 1.95 | C |
| Order block (last opposing candle before displacement) | 5 | 2 | 3 | 3 | 3.10 | B |
| OB validity filters (displacement, FVG left, liquidity taken) | 4 | 2 | 3 | 3 | 2.90 | B |
| Mitigation (first touch / OB invalidation state) | 4 | 2 | 5 | 3 | 3.40 | A |
| Breaker block | 4 | 1 | 2 | 2 | 2.10 | C |
| Mitigation block | 2 | 1 | 2 | 1 | 1.45 | C |
| Rejection block | 2 | 1 | 3 | 2 | 1.95 | C |
| Propulsion block | 2 | 1 | 2 | 1 | 1.45 | C |

Arithmetic check: FVG 1.0+0.6+1.25+0.75 = 3.60; size filter 0.6+0.9+1.0+1.0 = 3.50; fill state 0.8+0.6+1.25+1.0 = 3.65; CE 0.8+0.3+1.25+0.5 = 2.85; IFVG 0.6+0.3+0.75+0.5 = 2.15; BPR 0.4+0.3+0.75+0.5 = 1.95; VI 0.4+0.3+1.0+0.25 = 1.95; OB 1.0+0.6+0.75+0.75 = 3.10; OB filters 0.8+0.6+0.75+0.75 = 2.90; mitigation 0.8+0.6+1.25+0.75 = 3.40; breaker 0.8+0.3+0.5+0.5 = 2.10; MB 0.4+0.3+0.5+0.25 = 1.45; RB 0.4+0.3+0.75+0.5 = 1.95; PB 0.4+0.3+0.5+0.25 = 1.45.

Note on interpretation: the A-tier scores for FVG, fill state and mitigation come largely from P and D (crisp, causal, central to practice). They are good **features and state variables**, not demonstrated edges. The E scores are deliberately low.

---

## 1. Fair value gap (3-candle imbalance)

**Definition.** A price range left between candle 1 and candle 3 of a three-candle sequence that candle 2's range did not trade through, read as an inefficiency price is "expected" to revisit.

**Causal rule.**
```
at close of bar t (candle 3):
  bullish FVG: low[t] > high[t-2]        zone = [high[t-2], low[t]]
  bearish FVG: high[t] < low[t-2]        zone = [high[t], low[t-2]]
  optional: candle t-1 is a displacement candle (body/range or close beyond t-2 extreme)
  optional: size filter (see section 2)
```
- Confirmation lag: 0 bars after candle 3 closes; the zone is *knowable* at t and tradable from t+1. Label it at t, not at t-1 (the middle candle).
- Variants seen in the wild: the LuxAlgo script additionally requires `close[t-1] > high[t-2]` (middle candle closes beyond candle 1's extreme) and a relative size threshold. The `smartmoneyconcepts` package requires the middle candle to be bullish/bearish (`close > open`) and indexes the FVG at the middle candle, so its row `i` is only known after bar `i+1` closes. Using that column unshifted in a backtest is look-ahead.

**Mechanism.** The standard story: a one-sided burst (aggressive orders sweeping the book) leaves a price range that traded only briefly, so resting liquidity there is thin and later participants "rebalance". In a continuous double auction this explanation is weak for the *price* effect: a gap of this kind in an interbank FX feed means the three candles' ranges did not overlap, which is just a fast move. It is a velocity marker. A plausible but unproven secondary mechanism is that the unfilled range holds unexecuted orders from the burst. Strength: weak to moderate, untested directly.

**Evidence.**
- Forex Tester (vendor, EURUSD H1, 3,703 gaps, Jan 2021 to Jan 2024): 94.9% touched within a month; matched controls touched at about the same rate or higher (86.4% control vs 81.9% gap in a 581-pair test); edge-rejection 60.7% vs 58.6% (author calls it noise); trade win rate at 1:2 between a 24.6% floor and 30.9% ceiling against a 33.3% break-even, gross of spread; a "full confluence" setup (sweep + OB + BOS + HTF alignment) did *worse* than the plain gap on 5m/1h/4h. A second, pre-registered study over 260,838 gaps (EURUSD, GBPUSD, USDJPY, gold, a US tech index; 5m/1h/4h) is mentioned but its detailed numbers were not on the fetched page. Source: https://forextester.com/blog/fair-value-gap-backtest/ . Vendor of backtesting software; treat as indicative only.
- algolego FVG placebo test: pooled real-minus-placebo hit rate about -0.04 percentage points (interval about -1.2 to +1.1) across three markets; 14 measurements, none significant. Costs excluded. Source: https://de.tradingview.com/script/Kbq3WncE-Fair-Value-Gap-FVG-Statistics-with-Placebo-Control/ . Single-author script; each chart is one symbol/timeframe.
- MQL5 blog: FVG as a limit-entry zone on 28 FX pairs, weekly zones, 2R target, after costs: -0.16R per trade over 2,750 trades; no method of 11 passed pre-set criteria. Source: https://www.mql5.com/en/blogs/post/783344 . Blog; fixed single definition, so does not exclude other variants.
- Academic: Janse van Rensburg and Van Zyl (2025, JRFM) find no strong universal bias for weekend gaps to close at short distances in DJIA/NASDAQ/DAX (5-min data, 205 / 270 / 406 gaps). Different object (session gaps), so only weak support. https://ideas.repec.org/a/gam/jjrfmx/v18y2025i3p132-d1604237.html
- No source found for an FVG *predicting direction*. Honest summary: **no reproducible evidence of an edge; some evidence of no edge over matched controls.**

**Pitfalls.**
- Look-ahead from indexing the gap at the middle candle (see above).
- Mid vs bid/ask (inference, not found in a source; the Forex Tester page does not say which price series it used): a gap on bid candles and a gap on ask candles differ by the spread. A long limit fill triggers on the *ask* touching the zone while the zone drawn from bid candles is shifted down by the spread, and small gaps are comparable to the spread (the vendor reports a 1.6-pip round trip costs 1.78R on a 0.9-pip gap). Detect on one stated series and test fills against the executable side.
- Overlapping/consecutive gaps (impulse legs create several); merging rule (`join_consecutive` in the package) changes counts.
- Timeframe nesting: an M5 FVG inside an H1 FVG is the same event counted twice.
- Gaps form after a move in the same direction, so any outcome statistic is confounded with momentum/trend; the algolego author notes their placebo cannot match this.

**Scores.** P 5: appears in almost every ICT/SMC setup and is the most-used PD array. E 2: plausible velocity marker, but every matched-null test found no edge; no peer-reviewed support. D 5: three-bar inequality, no free parameters in the core definition, zero confirmation lag. F 3: useful context and a cheap label for "recent displacement", but likely redundant with ATR-normalized return / candle-range features. Composite 3.60, tier A (driven by P and D, not by proven edge).

---

## 2. FVG minimum-size filter (ATR fraction / spread multiple)

**Definition.** Discard FVGs whose height is below a threshold, expressed as a multiple of ATR, a percentage of price, or a multiple of the spread.

**Causal rule.**
```
h = zone_height
keep if h >= k * ATR(n)[t]          # e.g. k in [0.1, 0.5]; ATR computed through t (inclusive of candle 3 is fine, exclude future)
   or h / price >= thr              # LuxAlgo manual threshold %
   or h >= m * spread[t]            # recommended here for execution realism
```
LuxAlgo "Auto" threshold is the **cumulative mean of relative bar ranges** (not ATR): `cum((high-low)/low) / bar_index`. Note that the cumulative mean depends on how much history is loaded (non-stationary at chart start). Source: https://www.tradingview.com/script/jWY4Uiez/ . Confirmation lag: 0.

**Mechanism.** Two separate effects: (1) microstructural noise: tiny gaps are produced by ordinary bar-to-bar jitter and spread; (2) cost: a gap smaller than the round-trip spread cannot be traded profitably. Mechanism (2) is solid arithmetic; mechanism (1) is plausible.

**Evidence.**
- Forex Tester: gaps under 2 pips were crossed in a single move 65.3% of the time vs 12.7% for gaps over 10 pips, but the *control* levels show the same size gradient, so this is a size effect, not an FVG effect. Cost: a 1.6-pip round trip eats 1.78R on a 0.9-pip gap vs 0.12R on a 13.7-pip gap. https://forextester.com/blog/fair-value-gap-backtest/ (vendor).
- algolego OB study: a 2-ATR displacement filter moved the raw hit rate to 46.7% but only -0.6 percentage points vs the matched control (z -0.29), i.e. nothing. (OB, not FVG, but the same filter family.) https://www.tradingview.com/script/yFmy3VBi-Order-Block-OB-Statistics-Real-Win-Rate-vs-Random-Levels/
- No source tests how the *threshold choice* changes FVG predictive power against a null.

**Pitfalls.** Threshold is a free parameter that interacts with timeframe and session volatility (Asian vs London); fixed-pip thresholds break across regimes; ATR window choice; avoid choosing the threshold by in-sample outcome.

**Scores.** P 3: practitioners use "ignore tiny gaps" informally, with no standard number. E 3: the cost arithmetic is solid and the size gradient is documented, though not as a predictive edge. D 4: crisp once k is chosen, but one more free parameter. F 4: size relative to spread is directly relevant to M1/M5 scalping feasibility and is a natural continuous feature. Composite 3.50, tier A.

---

## 3. FVG fill / mitigation state

**Definition.** Per-FVG state describing how much of the gap price has since traded back into: untouched, partially filled (with fraction), fully filled, or closed-through.

**Causal rule.**
```
for each active FVG (bottom, top, dir) at bar t after creation:
  bullish gap (price returning down into it):
      penetration = (top - min(low[creation+1 .. t])) / (top - bottom)   clipped to [0,1]
      state: untouched if pen == 0; partial if 0<pen<1; filled if low <= bottom
      (the package's mitigation condition is `low <= top` i.e. first touch, not full fill)
  bearish: mirror with highs
  variants: wick-based (high/low) vs close-based mitigation
```
Confirmation lag: none, the state at t uses only bars <= t. Create the state vector as features (penetration fraction, bars since creation, touched-flag), not as the future "MitigatedIndex".

**Definitions in the wild differ.** The `smartmoneyconcepts` `MitigatedIndex` is the first bar at or after `i+2` whose low is at or below the zone top (bullish), i.e. **first touch**, not full fill. LuxAlgo marks a bullish FVG mitigated at the lower extremity (full fill) and shows only unmitigated gaps by default. Forex Tester counts "filled". Because definitions differ (touch vs half vs full vs close-through), published "fill rates" are not comparable.

**Mechanism.** Describes the zone's lifetime and strength of the revisit. As a state variable it is trivial and informative (an untouched, recent, large gap is the only kind a trader acts on). Predictive mechanism is as weak as for the FVG itself.

**Evidence.** Fill rates exist, but only as touch rates that match controls (above). The one non-trivial pattern: Forex Tester reports that gaps rejecting their edge still go on to fill 96.9% of the time, which again is consistent with price's tendency to revisit. No source shows partial-fill depth predicts the next move. Note the package's `MitigatedIndex` uses future bars by construction (so it is a *label*, valid for supervised targets but a leak as an input), and unmitigated gaps get `0` instead of NaN, which can be confused with bar 0 (per the source read through a summarizing tool; verify).

**Pitfalls.** Using the mitigation index as an input feature (leak); survivorship if only unmitigated zones are retained historically; partial-fill logic on tick data should use the executable side (ask for a bullish gap's revisit by a buyer's limit, bid for a seller's).

**Scores.** P 4: "is it filled yet" is central to how FVGs are used. E 2: only touch statistics that match placebo. D 5: crisp and causal if implemented as running min/max. F 4: a compact continuous state per zone that suits a bottleneck neuron and the `freshness` of every other zone concept. Composite 3.65, tier A.

---

## 4. Consequent encroachment (FVG midpoint)

**Definition.** The 50% level of an FVG (some ICT material uses it for OBs and other ranges too), used as a reaction/entry or invalidation level.

**Causal rule.** `CE = (top + bottom) / 2`, known at gap creation. Flags: `touched_CE` (price traded to CE), `closed_beyond_CE` (a candle closes beyond CE against the gap). Lag 0.

**Mechanism.** None specific beyond "halfway to balanced". It is a deterministic function of the gap edges.

**Evidence.** None found. No source tests CE reactions against a null. The Forex Tester finding that real gaps are touched at about the control rate says nothing about the midpoint. Anecdote and marketing only in the wider web; I did not open or cite any.

**Pitfalls.** Perfectly collinear with the zone edges (CE is a linear function of top/bottom), so as an independent feature it adds nothing; as a *threshold on penetration* (pen >= 0.5) it is redundant with the fill state in section 3. Outcome definitions "respected CE" vs "filled past CE" are arbitrary.

**Scores.** P 4: constantly mentioned in ICT material. E 1: no evidence. D 5: closed-form. F 2: redundant with zone edges / penetration fraction. Composite 2.85, tier B (kept as a derived feature only).

---

## 5. Inversion FVG (IFVG)

**Definition.** An FVG that price closes through, after which the same zone is read as support/resistance of the opposite sign.

**Causal rule.**
```
FVG active (bearish gap zone [bottom, top])
if close[t] > top   within N bars of creation:        # close-based inversion
     IFVG becomes bullish zone [bottom, top]; knowable at t
```
The only explicit rule found: a gap "inverts when a candle closes beyond its far edge within 96 bars" (a single TradingView post on NQ1!, not a standard). Wick- vs close-based inversion and the time limit N are not standardized. Source: https://tradingview.com/ideas/ifvg . Lag: 0 after the inverting close; the *trade* is conditional on a later retest.

**Mechanism.** Support/resistance polarity flip: failed barriers change role. This is a general idea (stops placed beyond a level, then flipped positioning). Its application to FVG-specific zones, as opposed to ordinary price levels, is unsupported.

**Evidence.** The same post claims a measurement of "every inverted fair-value gap on NQ futures since 2010" that found "On their own they are a coin flip"; no sample size, data source or method was given, so it is anecdotal. No other test found. Pages I opened for this concept describe it only qualitatively.

**Pitfalls.** Heavy overlap with BOS/CHoCH, breaker blocks, and support-resistance flips; N is arbitrary; sequences of FVGs inverting each other create combinatorial duplicates.

**Scores.** P 3: popular in recent ICT-derived (2023+) content, not in the core 2016-2017 mentorship material (my recollection, unverified). E 1: only an unverifiable "coin flip" claim. D 3: causal, but trigger and window are free. F 2: redundant with FVG state plus a close-through flag. Composite 2.15, tier C.

---

## 6. Balanced price range (BPR)

**Definition.** The price overlap between a bullish FVG and a bearish FVG formed in quick succession (a "double FVG").

**Causal rule.**
```
for new FVG G_new at t, for each active opposite FVG G_old within last L bars:
   overlap = [max(G_new.bottom, G_old.bottom), min(G_new.top, G_old.top)]
   if overlap.height > 0 (and >= size filter): BPR = overlap, known at t
```
The opened script uses a lookback setting and a "max BPR length" cap on distance between the two FVGs; its exact algorithm was not shown (inferred from settings). Source: https://www.tradingview.com/script/9Ylk05RI-HTF-BPR-Balanced-Price-Range/ . Lag: 0 after the second gap.

**Mechanism.** A fast move and a fast reversal through the same prices implies two-sided aggression at those prices; whether that makes the area a stronger reaction level than either gap is asserted, not shown. Weak.

**Evidence.** None found. FVG-null tests suggest the building block has no demonstrated edge, and the overlap condition cannot rescue it without its own test. Also rare, so sample sizes will be small per timeframe.

**Pitfalls.** Rare events; exact-overlap condition is sensitive to the size filter; collinear with a V-shaped reversal pattern (expressible via FVG + opposite FVG features).

**Scores.** P 2: secondary concept. E 1: none. D 3: causal but with lookback and size parameters. F 2: sparse; the model can derive it from two FVG neurons. Composite 1.95, tier C.

---

## 7. Volume imbalance

**Definition.** A gap between the *bodies* (close of one candle and open of the next) of consecutive candles, even if wicks overlap. Not to be confused with order-book volume imbalance.

**Causal rule.**
```
bullish VI at t: min(open[t], close[t]) > max(open[t-1], close[t-1])  (bodies do not overlap, wicks may)
zone = [max(open[t-1],close[t-1]), min(open[t],close[t])]; lag 0
```
**Important for this project:** in a continuous 24h interbank quote series, `open[t] == close[t-1]` (or within a tick) almost always, so body gaps are essentially nonexistent except at the weekly open. Dukascopy-derived candles built from ticks will have this property unless the candle builder inserts a gap. This concept is an equities/futures-session artefact.

**Mechanism.** Same as FVG, weaker. **Evidence.** None found; I opened no source for it, and no academic/study evidence was located in my search.

**Scores.** P 2: niche. E 1: none. D 4: crisp. F 1: structurally near-empty on continuous EURUSD ticks (apart from the Sunday open; weekend gaps are a separate, studied phenomenon, see Janse van Rensburg and Van Zyl above, with no strong closing bias on indices). Composite 1.95, tier C.

---

## 8. Order block (last opposing candle before displacement)

**Definition.** The last down-candle before a bullish displacement (last up-candle before a bearish one), taken as the footprint of institutional orders and a future reaction zone.

**Competing definitions** (the main reason D is only 3):
1. **Last opposite-color candle before an impulse** (generic); the impulse is defined by N consecutive same-direction candles (the MQL5 study's "5-candle" finder) or by a displacement size.
2. **ICT / structure version:** after a market structure shift (a close beyond a swing), the last opposite candle with the extreme low (high) before the break (MQL5 "ICT" variant: lowest low down-close candle before the break, entry at its open, stop beyond its low).
3. **Package version (`smartmoneyconcepts`):** at the bar `c` where `close > high of the last swing high`, the OB candle is `c-1`, or the lowest-low candle between that swing and `c-1`; zone is that candle's range. `OBVolume` is volume of bars summed with the two previous; `Percentage` is min/max of high/low volume. Per the source read, the *bullish default-case top/bottom appear swapped* (may produce top < bottom when the break follows the swing by one bar) and the bullish/bearish mitigation index is inconsistent; verify before reuse.
4. **Zone bounds:** body-only vs full range vs wick; "open of the candle" as proximal line.
5. **Volumetric variants** (LuxAlgo-style) use volume as strength; not meaningful on FX tick volume, which counts quote updates, not traded size.

**Causal rule (recommended minimal, all structure derived from confirmed pivots only).**
```
pivot confirmation: swing high at t_s confirmed at t_s + k (k bars right of pivot)   # k is the lag
at bar c: if close[c] > last_confirmed_swing_high (not yet used):
    search bars s in (swing_bar, c-1] for the last down-close candle
    OB = range (or body) of that candle; known at c; tradable from c+1
```
Confirmation lag: k bars for the swing plus the break; **the zone is placed in the past (candle before c) but is only knowable at c.** Labelling it at its own candle is a look-ahead leak.

**Mechanism.** The institutional-footprint story: large players accumulate against the prior move, then their remaining unfilled orders sit at the origin of the displacement; price returns to "mitigate" them. This is a narrative; no public, testable mechanism for retail-observable candles exists. Alternative: it is a local support/resistance level from the start of an impulse (a generic price-memory effect). Strength: weak.

**Evidence.**
- algolego placebo study (EURUSD, BTCUSDT, ES1!; 31 runs, 23 estimates): no configuration met the pre-set rule (|z| > 2 and replication on two other instruments). Mean of 23 estimates -0.87 percentage points (a synthetic-random null gave -0.44). Most precise combined -1.73 pp with an interval including zero. EURUSD 30m had -4.9 pp (z -2.69), which failed replication elsewhere and combined across two periods to -1.23 pp (z -0.55). Raw baselines for levels with no special meaning ranged 47.3% to 52.3%, so a raw 50% comparison is not a benchmark. https://www.tradingview.com/script/yFmy3VBi-Order-Block-OB-Statistics-Real-Win-Rate-vs-Random-Levels/ . Author-run, single script, BOS-close definition only.
- MQL5 blog (28 FX pairs, 2016 to 2026): 5-candle OB +0.02R per trade on weekly zones after costs (383 trades), ICT-style OB -0.09R (1,210 trades); about +0.11R and +0.01R before overnight financing; random boxes of similar size also lose after costs; none passed pre-registered criteria. https://www.mql5.com/en/blogs/post/783344 . Blog.
- No peer-reviewed support. No source showing OB reaction rates *above* a matched null.

**Pitfalls.** Multiple competing definitions; swing parameter `swing_length` (the package's default is 50, doubled to a window of 100, so confirmation lag is about 50 bars while `ob()` treats any earlier swing as known, which the summarizing read flagged as look-ahead); overlap with BOS/MSS, FVG ("an OB with an FVG after it"), and breaker; overlapping stacked OBs; heavy cherry-picking in discretionary use; survivorship if only unmitigated zones are drawn.

**Scores.** P 5: the most-cited SMC zone, in nearly every setup. E 2: no reproducible edge over matched random zones; plausible but unproven. D 3: causal definitions exist, but at least five competing variants, a swing-parameter and a confirmation lag. F 3: useful as a zone/context label and as a target for a bottleneck neuron, but redundant with structure break plus impulse origin. Composite 3.10, tier B.

---

## 9. Order block validity filters (displacement, FVG left behind, liquidity taken)

**Definition.** Extra conditions that "qualify" an OB: (a) impulse size >= k ATR; (b) the impulse leaves an FVG; (c) the OB candle (or the swing before it) swept prior liquidity (equal highs/lows or a swing extreme); (d) unmitigated/first-touch only; (e) higher-timeframe alignment.

**Causal rule.**
```
valid_OB = OB(c) and
   (disp: (close[c]-low[ob_candle]) >= k*ATR[c])         # OB-to-break displacement
   and (fvg_left: exists FVG among bars (ob_candle .. c])
   and (liq: low[ob_candle] < min(low over last M bars before ob_candle) or swept a labeled liquidity pool)
   and not previously mitigated
```
All fields are known at c. Lag: that of the OB plus that of the liquidity/swing definitions used.

**Mechanism.** Filters aim to separate impulse-origin zones from random counter-trend candles. "FVG left behind" and "displacement >= k ATR" are largely the same information (a fast, one-sided move). "Liquidity taken" adds a stop-run narrative (see the liquidity file in this folder).

**Evidence.** The 2-ATR displacement filter in the algolego OB study: raw hit rate 46.7% (z -1.83 vs 50%), but only -0.6 pp (z -0.29) against its matched control. In the Forex Tester data, a full confluence stack (sweep + OB + BOS + HTF alignment) was worse than the plain FVG on all three timeframes tested (e.g. 23.0% vs 33.5% at 4h, 1:2 target). Both vendor/author sources; neither supports the filters as improving outcomes. No source tests "liquidity taken" for OBs in isolation.

**Pitfalls.** Stacking filters multiplies the researcher's degrees of freedom and shrinks the sample (small-n overfit); conditions are collinear (displacement, FVG, BOS); each adds its own look-ahead risk.

**Scores.** P 4: practitioners rely on these confluences. E 2: the only tests found show no improvement. D 3: individually definable, with many parameters. F 3: better as separate, independently supervised neurons (displacement, FVG, sweep) than as one baked-in "valid OB" label. Composite 2.90, tier B.

---

## 10. Mitigation (first touch) / zone invalidation state

**Definition.** The event of price first returning to a zone (OB or FVG), and the follow-up state: touched / reacted / closed through (invalidated).

**Causal rule.**
```
for zone Z (top, bottom, dir) created at t0:
   touched[t]      = any bar in (t0, t] with low <= top (bullish zone)           # wick touch
   mitigated_close = any close in (t0, t] <= top   or  <= bottom (full)          # close-based
   invalidated[t]  = close[t] < bottom (bullish zone)                            # closed through
   (package option close_mitigation uses min(open, close) / max(open, close) for the body instead of wicks)
```
Lag: none (running state). Choose and document one of wick vs close, and executable-side prices (ask for buyers).

**Mechanism.** Bookkeeping: "unmitigated orders" resting in the zone get absorbed on first touch. Strength of the mechanism for FX: weak (OTC, no central order book).

**Evidence.** Behavioral claim that first touch is the strongest is not tested in any source I opened. The placebo studies score entries at the first return to the zone, i.e. they test exactly "first-touch reactions," and find no edge over matched levels.

**Pitfalls.** Wick- vs close-based definitions give different zones; the package's bullish and bearish branches reportedly use different mitigation anchors (per the summarized source); retaining zones indefinitely creates survivorship; "first touch" on M1 ticks vs M5 bars shifts when the touch is recorded.

**Scores.** P 4: "unmitigated" is a core qualifier in SMC. E 2: first-touch reaction tests found no edge over placebo. D 5: simple running state. F 3: needed bookkeeping for every zone neuron, but not signal. Composite 3.40, tier A.

---

## 11. Breaker block

**Definition.** A failed order block: price breaks through an OB (often after a liquidity sweep) and the block then acts as resistance/support in the opposite direction on a retest.

**Causal rule.**
```
OB (bullish) known; later close[t] < OB.bottom  (close-through), optionally after a liquidity sweep above/below a swing in between
=> breaker = same zone with flipped direction, active from t; tradable on a retest from below
```
Community indicator documentation separates *breaker* (failure after a liquidity sweep) from *mitigation block* (failure without the sweep); I found this only in indicator documentation, not an ICT primary source. Lag: 0 after the break, plus the OB's own lag.

**Mechanism.** Polarity flip of a failed level and trapped traders. Plausible as a generic S/R-flip idea; no specific support for the OB-specific version.

**Evidence.** None specific. The `smartmoneyconcepts` package keeps a "breaker" flag internally but does not expose a breaker indicator.

**Pitfalls.** Depends fully on OB definition and sweep definition (compounded parameters); heavy overlap with IFVG and CHoCH; definition ambiguity between breaker and mitigation block.

**Scores.** P 4: core ICT idea. E 1: none. D 2: compounds two ambiguous definitions. F 2: a derived combination of OB state and structure break. Composite 2.10, tier C.

---

## 12. Mitigation block

**Definition.** A failed OB (price breaks it) *without* a prior liquidity sweep, which then acts as opposite-side supply/demand (per community docs).

**Causal rule.** Same as the breaker with `sweep == False`. Lag as above.

**Mechanism / evidence.** As for breaker; no independent tests found. Note the term "mitigation block" is distinct from the generic verb "mitigation" (section 10).

**Pitfalls.** Defined by the *absence* of a condition, which is fragile; confusing terminology.

**Scores.** P 2: minor concept. E 1: none. D 2: negative-condition definition. F 1: near-duplicate of the breaker. Composite 1.45, tier C.

---

## 13. Rejection block

**Definition.** The wick zone of a swing-extreme candle (the long wick at a high/low), treated as an area of rejection to be retested.

**Causal rule.**
```
at confirmed swing high candle j: RB = [max(open[j], close[j]), high[j]]  (upper wick); mirror for lows
known at pivot confirmation (k bars after j)
optional: wick/range >= w
```
Lag: that of the pivot confirmation.

**Mechanism.** Rejection wicks mark prices where aggressive buyers/sellers lost; a swing-wick/pin-bar story. Weak.

**Evidence.** The MQL5 study includes "swing wick" and "pin bar" methods as comparison methods, closest in spirit: weekly zones after costs -0.12R (3,343 trades) and -0.02R (1,109 trades); neither passed. Source: https://www.mql5.com/en/blogs/post/783344 (blog). That is analogous evidence, not a test of the ICT rejection block per se.

**Pitfalls.** Overlaps with swing/pivot concepts and pin-bar features; lag from pivot confirmation.

**Scores.** P 2: secondary. E 1: nearest analog failed after costs. D 3: precise once the pivot rule is chosen. F 2: derivable from candle-shape plus swing features. Composite 1.95, tier C.

---

## 14. Propulsion block

**Definition.** An order block that is itself formed in (or taken by) a prior OB's range, with price accelerating away on a retest ("an OB that respects another OB").

**Causal rule (my formalization; no canonical source opened).**
```
OB2 (a small opposing candle) whose range overlaps/sits inside an earlier unmitigated OB1 in the same direction,
and a displacement follows OB2 ; known at the break bar.
```
Lag: that of two OBs.

**Mechanism / evidence.** None found. I could not find a rigorous or even consistent definition; I'm flagging that the rule above is my own reconstruction, not a source.

**Scores.** P 2: niche. E 1: none. D 2: ambiguous definition. F 1: sparse and redundant with nested OBs. Composite 1.45, tier C.

---

## 15. Methodology note: how "fill rate" / "respect rate" has been measured

Not a scored concept; this is what the label design needs.

| Source | Event definition | Null | Result |
|---|---|---|---|
| Forex Tester (vendor) | Touch of gap within 30 days (EURUSD H1, 1-min resolution) | Twin level at the same time, direction, size, at third candle's close | 94.9% touched; control touched equally or more (86.4% vs 81.9% in the 581-pair test) |
| algolego FVG / OB (TradingView) | First barrier hit at +/-R after the first return to the zone; ambiguous bars scored as misses; non-resolving zones censored | Placebo zones of equal height, direction, distance, at bars with no event | Real minus placebo about 0 pp (FVG pooled -0.04; OB combined -1.73 with CI including 0) |
| MQL5 blog | Limit entry at proximal edge, stop 1 pip beyond distal edge, 2R target, 26-bar limit, costs included | 5 random boxes per zone, same size and distance | No method of 11 passed; random boxes also lose after costs |
| Janse van Rensburg and Van Zyl (JRFM 2025, academic) | Weekend session gaps closing at various distances (5-min data) | Chi-square and regression against random movement | No strong universal short-distance closing bias |

Guidance (partly my reasoning, anchored on the above):
- A raw "% filled" or "% respected" is not interpretable without a **matched placebo** (same height, direction, distance from price, same timing and delay). The studies above show raw hit rates of 47% to 52% on meaningless levels, and drift/trend alone can push raw rates to 59.6% (long) / 38.8% (short) on a pure random walk with drift.
- Choose the label's *horizon* and *barrier* explicitly (touch within N bars vs reaction of >= x ATR before a stop). Touch within a long horizon is almost always true.
- Censoring: zones that reach neither barrier need an explicit rule (the algolego studies drop them; the MQL5 study excludes the unresolved).
- Ambiguous bars (both barriers in one candle): resolve with tick/M1 data, not an assumption. On tick data this can be done exactly.
- Single-run resolution is coarse: the algolego author reports differences below about 1.2 pp cannot be told from noise at their sample size, and unresolved sample under about 1,000 zones gives wide intervals.
- Costs: the vendor shows a 1.6-pip round trip costs more than the whole gap for sub-1-pip gaps; report net of spread on the executable side.
- Mid vs bid/ask: no source specified its price series (Forex Tester does not say). For this project, detect zones on a stated series (suggest mid for geometry) and evaluate fills/touches on the executable side (ask for long entries, bid for shorts). A 3-candle FVG on mid and one on bid/ask can differ for small gaps, which are the common case on M1/M5.

---

## Implications for the concept-bottleneck model

1. **Do not expect label-level edge from zone concepts.** The only matched-null tests (vendor and single-author, unreviewed but consistent) find FVG and OB reactions indistinguishable from random zones, including on EURUSD. Treat these neurons as *context/structure features*, not alpha. Success of the concept layer is measured by whether the concept is recoverable and stable, and downstream edge must be validated separately against a placebo-zone baseline (the same design as above can be run on this project's Dukascopy data).
2. **Supervise the crisp, causal primitives; derive the rest.** Recommended supervised neurons: FVG presence/direction, FVG size in ATR and in spread multiples, FVG penetration/fill-state (section 3), zone age, and an OB/impulse-origin neuron. Treat CE, IFVG, BPR, breaker, mitigation block, rejection block and propulsion block as *derived/auxiliary* (functions of FVG state, OB state and structure breaks), or omit them. They add parameters and sparse labels with no evidence.
3. **Label timing is the main leak risk.** Several detectors place the zone at an earlier bar than the bar where it becomes knowable (FVG indexed at the middle candle; OB placed at the origin candle but triggered at the breakout; swing-dependent OBs with a long confirmation lag; the package's `MitigatedIndex` uses future bars). Store `(zone_bar, known_at_bar)` for every label and train only with `known_at <= t`. Treat `MitigatedIndex`-style columns as *targets* only.
4. **Separate "geometry" from "outcome".** Label zone existence, size, freshness and touch state causally; keep "did it respect/fill" as a separate, future-looking *target* with an explicit horizon, barrier, tie-breaking rule and placebo comparison. Never mix the two.
5. **Price-series policy.** Pick one for detection (mid, bid, or ask) and evaluate execution on the executable side; for M1/M5 scalping, most FVGs are comparable to the spread, so a spread-multiple size gate (section 2) should be a first-class feature rather than a post-hoc filter.
6. **Redundancy control.** FVG presence, displacement/impulse size, BOS and OB-validity filters overlap strongly. Use a concept-correlation check (and an orthogonality penalty or grouping) so that "FVG left behind", "displacement >= k ATR" and "BOS" do not become three neurons for one thing. Nested multi-timeframe duplicates (M5 FVG inside H1 FVG) need an explicit timeframe tag.
7. **Open questions to put to the user (not answered by the literature found).** Which OB definition is the intended label (impulse-N-candle, structure-break, or package)? Wick-based or close-based mitigation? Detection series (mid vs bid/ask)? These change labels materially, and no evidence ranks them.
