# 01 - Market structure (SMC/ICT)

Scope: swing highs/lows, internal vs swing structure, BOS, CHoCH, MSS, strong/weak highs and lows, dealing range, HTF bias alignment, displacement, plus two related concepts (structure-state / HH-HL trend label, magnitude-filtered swings). Scored per `RUBRIC.md`. Composite = 0.20P + 0.30E + 0.25D + 0.25F. Tiers: S >= 4.0, A 3.4-3.99, B 2.8-3.39, C < 2.8.

## Summary table

| Concept | P | E | D | F | Composite | Tier |
|---|---|---|---|---|---|---|
| Swing high/low (n-bar fractal pivot) | 5 | 3 | 4 | 4 | 3.90 | A |
| Magnitude-filtered swings (ATR/zigzag threshold) | 2 | 3 | 4 | 4 | 3.30 | B |
| Structure state / trend label (HH-HL vs LH-LL) | 5 | 2 | 4 | 5 | 3.85 | A |
| Internal vs external (swing) structure | 4 | 2 | 4 | 4 | 3.40 | A |
| BOS (break of structure) | 5 | 3 | 4 | 4 | 3.90 | A |
| CHoCH (change of character) | 5 | 2 | 3 | 4 | 3.35 | B |
| MSS (market structure shift) | 4 | 1 | 3 | 3 | 2.60 | C |
| Strong vs weak high/low | 3 | 1 | 2 | 2 | 1.90 | C |
| Dealing range | 4 | 2 | 3 | 3 | 2.90 | B |
| HTF bias alignment (multi-timeframe) | 5 | 3 | 4 | 4 | 3.90 | A |
| Displacement (qualifier) | 4 | 2 | 4 | 4 | 3.40 | A |

## Evidence base, and how much to trust it

Sources actually opened for this file:

- Osler, "Currency Orders and Exchange-Rate Dynamics" (NY Fed Staff Report 125, 2001; J. Finance 2003): <https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr125.pdf> (text read from the downloaded PDF).
- Osler, "Support for Resistance" (FRBNY Economic Policy Review, July 2000): <https://www.newyorkfed.org/medialibrary/media/research/epr/00v06n2/0007osle.html> (text read from the downloaded PDF).
- Lo, Mamaysky, Wang, "Foundations of Technical Analysis" (J. Finance 2000): <https://web.mit.edu/Alo/www/Papers/techanal.html> (abstract page only).
- Neely, Weller, Ulrich, "The Adaptive Markets Hypothesis: Evidence from the FX Market" (JFQA 2009): <https://econpapers.repec.org/RePEc:cup:jfinqa:v:44:y:2009:i:02:p:467-488_09> (abstract only).
- Moskowitz, Ooi, Pedersen, "Time series momentum" (JFE 2012): <https://econpapers.repec.org/RePEc:eee:jfinec:v:104:y:2012:i:2:p:228-250> (abstract only).
- `smartmoneyconcepts` package: <https://github.com/joshyattridge/smart-money-concepts> (README) and <https://raw.githubusercontent.com/joshyattridge/smart-money-concepts/master/smartmoneyconcepts/smc.py> (source; my reading of it came through a summarising fetch tool, not a line-by-line read, so re-verify before copying logic).
- LuxAlgo library: swing high/low <https://www.luxalgo.com/library/concept/swing-high-low.md>, change of character <https://www.luxalgo.com/library/concept/change-of-character/>; LuxAlgo SMC script page <https://www.tradingview.com/script/CnB3fSph-Smart-Money-Concepts-LuxAlgo/> (feature list only, no source shown).

Honest framing of what the evidence does and does not say:

1. **No source I found tests SMC structure labels (BOS/CHoCH/MSS/strong-weak/dealing range) directly.** The LuxAlgo pages explicitly cite no studies, data or failure rates; they are product-promotional library pages. Treat all SMC-specific claims as practitioner convention.
2. **What exists is adjacent evidence**, and it is dated and not about swing breaks:
   - Osler (2000): published support/resistance levels from six FX firms (USD/DEM, USD/JPY, USD/GBP, Jan 1996-Apr 1998, 1-minute quotes) were bounced 60.8% of the time on average vs 56.2% for random levels, and in all 16 firm-currency pairs the published levels beat random. The paper says predictive power differed across firms and currencies and appeared to last at least five business days. The edge is about 4.6 percentage points on bounce frequency, before any cost analysis (not a tradable-profit result).
   - Osler (2001/2003): 9,700 stop-loss/take-profit orders at one dealing bank (Sep 1999-Apr 2000). Take-profit orders cluster at round numbers; stop-loss orders cluster just beyond round numbers. The paper reports that the average move in the 15 minutes after crossing a round number is larger than after crossing arbitrary levels (a claim attributed to Osler 2001 in the paper's literature review; I did not locate the table itself). This is a mechanism for "break then continue" and "level then bounce", at round numbers specifically, from one bank's order book. It does not show that swing highs/lows hold clustered stops (that is plausible, not demonstrated in what I read).
   - Lo/Mamaysky/Wang (2000): nonparametric kernel smoothing to detect chart patterns in US stocks 1962-1996; some patterns carry "incremental information". Abstract only; equities, daily data; effect size not stated there.
   - Neely/Weller/Ulrich (2009): FX technical-rule excess returns of the 1970s-80s were genuine, but vanished for filter and moving-average rules by the early 1990s; less-studied rules declined but probably did not vanish. This is a standing warning that any published, widely used rule decays.
   - Moskowitz/Ooi/Pedersen (2012): time-series momentum across 58 futures including currencies, persisting 1-12 months then partially reversing. Supports trend persistence on monthly horizons; says nothing about M5 behaviour.
3. Everything else below is mechanism reasoning, marked as such.

---

## 1. Swing high / swing low (n-bar fractal pivot)

**Definition.** A bar whose high (low) is the highest (lowest) among `n` bars on each side.

**Causal rule.**
```
# evaluated at the close of bar t (only bars <= t exist)
c = t - n                                   # candidate pivot bar
swing_high_confirmed(t) = high[c] > max(high[c-n..c-1]) and high[c] >= max(high[c+1..t])   # tie rule must be fixed
swing_low_confirmed(t)  = low[c]  < min(low[c-n..c-1])  and low[c]  <= min(low[c+1..t])
event_time = t (confirmation bar), pivot_price_time = c
```
Parameter: `n` (left = right is the usual symmetric case; they can differ). A 5-bar fractal is n=2. Confirmation lag is exactly `n` bars. Optional: enforce alternation (drop the weaker of two consecutive same-type pivots). The alternation filter in the `smartmoneyconcepts` package is applied after the fact over the whole series, so a pivot can be removed later; in a live system it must be applied incrementally and the "removed" case handled as an event.

Reference implementations:
- `smartmoneyconcepts.swing_highs_lows(ohlc, swing_length=50)`: per its source, `swing_length` is doubled internally and a swing is where the bar equals the rolling max/min over a window extending `swing_length // 2` bars to each side, so the default 50 means 50 bars of right-side confirmation. Alternation is enforced by a repeated cleanup loop, and the first/last element handling writes to index 0 and -1 (flagged in the source as written, a quirk worth checking). The README never mentions look-ahead.
- LuxAlgo states the lag plainly: a swing high with strength 5 is knowable only five bars after it printed, and tools that act on the pivot bar rely on information that was not available in real time.
- A TradingView script writeup (search result only, I did not open the page, so not cited as evidence) reports a 0.36% average move between pivot and confirmation on BTC 15m at length 5; I cannot verify it. The point stands by construction: with intraday EURUSD, the part of the move from pivot to confirmation is gone before the label exists.

**Mechanism.** A pivot marks a local price level where the market reversed; stops of the opposing side (sell stops below swing lows, buy stops above swing highs) plausibly rest just beyond it. Strength: moderate for the "level that others see" argument; Osler's order data supports clustering at round numbers and just beyond them, not directly at swing extrema.

**Evidence.** Indirect. Osler 2000 shows levels derived from recent prices by technical analysts do predict bounces above chance (60.8% vs 56.2%); the published levels were not necessarily n-bar fractals. Lo et al. show that smoothed-price extrema patterns carry some information in equities. Nothing I found tests an n-bar fractal in EURUSD M5/M15.

**Pitfalls.**
- Look-ahead is the dominant trap: labelling the swing at bar `c` in the training set, when it could only be known at `c+n`, gives the model future information. Always stamp the feature at `t`, store `c` only as an attribute.
- Parameter sensitivity: `n` selects the scale; results across `n` are not independent.
- Equal highs (ties) change the label depending on `>` vs `>=`; fix it.
- Redundant with internal/swing structure (just two values of `n`) and with liquidity pools (equal highs/lows are swing clusters).

**Scores.** P=5: every SMC structure concept is built on swings. E=3: plausible mechanism and adjacent studies, no direct test. D=4: one parameter and fully causal if stamped at confirmation, but the lag costs `n` bars. F=4: a necessary primitive for most neurons, but the raw pivot flag itself is low-signal. Composite 3.90, tier A.

---

## 1b. Magnitude-filtered swings (ATR / zigzag threshold)

**Definition.** A swing is accepted only if the move from the previous opposite swing is at least `k * ATR(m)` (or a percentage).

**Causal rule.**
```
# track running extreme since last confirmed pivot (state machine)
dir = last_pivot_type
if dir == LOW:   # seeking next high
    if high[t] > cur_ext: cur_ext = high[t]; ext_idx = t
    elif cur_ext - low[t] >= k*ATR[t]:  confirm swing_high at ext_idx (event time t); dir = HIGH; reset ext to low[t]
# mirror for dir == HIGH
```
Parameters: `k`, ATR length `m`. Confirmation lag is variable (the time to retrace `k*ATR`), so it is bar-count-free and volatility-adaptive. LuxAlgo describes the optional magnitude filter as a minimum move between opposing swings expressed as a percentage or ATR multiple.

**Mechanism.** Removes noise pivots in low-volatility chop; scale adapts to regime, which helps in FX where session volatility varies by a factor of several (Asia vs London/NY).

**Evidence.** None specific. The idea is related in spirit to the smoothing in Lo et al. (kernel regression to extract extrema), but that is a different procedure.

**Pitfalls.** Two parameters; the zigzag state machine repaints the *current* leg, which is fine only if the current extreme is not used as a confirmed swing. Do not compute using a retrospective zigzag (e.g. a library `zigzag` over the full array), which uses the full series.

**Scores.** P=2: SMC practitioners mostly use fractals or fixed `swing_length`, not ATR. E=3: same adjacent evidence as above; adaptive scale is sensible. D=4: causal if implemented as a state machine. F=4: likely better regime-robustness than a fixed `n`, especially across sessions. Composite 3.30, tier B.

---

## 2. Structure state / trend label (HH-HL = up, LH-LL = down)

**Definition.** A discrete state (bullish / bearish / undefined) derived from the sequence of confirmed swings.

**Causal rule.**
```
state updates only at swing-confirmation or break events
bullish if last two confirmed highs ascending AND last two confirmed lows ascending
bearish if both descending
else: carry previous state (or "range")
```
Alternative (LuxAlgo-style): a `trend` variable flipped by break events; BOS = break in the trend direction, CHoCH = break against it (see sections 4 and 5). The two definitions can disagree for several bars.

**Mechanism.** Encodes persistence of direction on a chosen scale; consistent with trend-following logic and time-series momentum at long horizons.

**Evidence.** Only horizon-mismatched: Moskowitz et al. find momentum for 1-12 months across 58 futures including currencies; Neely et al. say FX trend rules lost their edge for simple filters/MAs after the early 1990s. Nothing at intraday SMC horizons.

**Pitfalls.** Initialization state, "undefined" periods, and the fact that it is a function of lagged pivots (so it lags price by at least `n` bars at every flip). It is also not independent of BOS/CHoCH: they are its transitions.

**Scores.** P=5: bias is the first question every SMC trader asks. E=2: only distant analogues. D=4: crisp once swings are fixed; two competing conventions. F=5: the most useful single contextual neuron: a compact summary of the swing sequence and the gate for the other concepts. Composite 3.85, tier A.

---

## 3. Internal vs external (swing) structure

**Definition.** Two nested structure layers: short-lookback pivots ("internal") inside the dominant, longer-lookback pivots ("swing/external").

**Causal rule.** Run the same pivot + break logic with two lengths, `n_int` < `n_ext`. LuxAlgo's SMC script uses this split (short pivot length for internal, longer for swing; internal structure drawn with dashed lines, swing with solid, per the TradingView page; the actual lengths are in Pine source I did not see). The `smartmoneyconcepts` package has no internal/swing split: you call `swing_highs_lows` at different `swing_length` values yourself. A practical convention: internal = 3-5 bars, external = 20-50 bars on the same timeframe, or use a higher timeframe for external structure (see section 9).

**Mechanism.** Multi-scale price action: lower-scale breaks inside a higher-scale range are pullbacks/continuations; the higher-scale break matters more. Strength: plausible, standard fractal thinking; no market-microstructure paper isolates it.

**Evidence.** None direct.

**Pitfalls.** Internal and external are a continuum, so labels are arbitrary at the boundary; one pivot can be both. LuxAlgo advertises a confluence filter for "non-significant internal breakouts" (page text), which acknowledges high noise at the internal level.

**Scores.** P=4: pervasive in LuxAlgo-style tooling and in "internal CHoCH into external BOS" narratives. E=2: no tests. D=4: two parameters, causal. F=4: gives the model scale-separated context; mostly redundant with using two `n` values or two timeframes. Composite 3.40, tier A.

---

## 4. BOS (break of structure)

**Definition.** Price closes beyond the most recent relevant swing high (in an uptrend) or swing low (in a downtrend), i.e. a continuation break.

**Causal rule.**
```
# uptrend state, last_confirmed_swing_high H (confirmed at bar <= t)
BOS_bull at t  iff  close[t] > H.price  and  not already_broken(H)  and state == bullish
# optional variants: wick break (high[t] > H) instead of close; require close beyond by x * ATR; require displacement (section 11)
```
Parameters: swing length `n`; close vs wick; optional buffer. Confirmation: at the break bar's close (no extra lag beyond the swing's `n`). The break event itself is only valid at `t`; stamping it back to the swing bar is look-ahead.

What the package does (as I read the source through a summarising tool): `bos_choch` takes the last four confirmed swings `s0..s3`; bullish BOS = `s0 < s2 < s1 < s3` (higher low then new high), the level is `s1`, `BrokenIndex` is found by scanning forward for the first close (if `close_break=True`) above the level, and the output is written at the index of `s1`. So: (a) it looks ahead for the break, and (b) the signal requires `s3` to be confirmed, which takes `swing_length`-ish further bars, and (c) the output is backdated to `s1`. **This package's BOS/CHoCH columns cannot be used as causal training labels without re-timestamping.** Its README says nothing about this. Note also the pattern definition differs from LuxAlgo's break-vs-trend-state definition.

**Mechanism.** A close beyond a prior pivot triggers resting stop and breakout orders, and signals that the prior supply/demand balance failed (Osler: stop-loss orders cluster just beyond round numbers and push rates past them; Osler 2001, as quoted in the 2001 paper, finds larger average 15-minute moves after crossing round numbers than after arbitrary levels). Moderate mechanism; the strongest parts are for round numbers, not swing extrema.

**Evidence.** Indirect only (Osler, above; Moskowitz et al. on long-horizon persistence). No test of swing-break continuation at M5/M15 in EURUSD. Neely et al. suggest simple, well-known breakout/filter rules lost their FX edge historically.

**Pitfalls.** Wick vs close changes the event frequency a lot; the "relevant swing" is ambiguous (most recent vs the one that set the last extreme); false breaks are common in ranges; the event overlaps heavily with displacement, with liquidity sweeps (a wick through a swing that closes back is a sweep, not a BOS) and with the structure state (BOS preserves it).

**Scores.** P=5: BOS is the core trigger in nearly every SMC model. E=3: the break-and-continue mechanism has real microstructure support at round numbers; swing-level support is by analogy. D=4: crisp given swings; the close-vs-wick and swing-selection choices are the parameters. F=4: a natural supervised neuron and the clearest event label; value depends on being measured at M5/M15 with spread-aware outcomes. Composite 3.90, tier A.

---

## 5. CHoCH (change of character)

**Definition.** The first break against the prevailing structure: in an uptrend, a close below the most recent meaningful higher low; in a downtrend, a close above the most recent lower high (LuxAlgo library definition).

**Causal rule.**
```
# state == bullish, L = the swing low that produced the latest swing high (the "protected" low; strict reading)
CHoCH_bear at t  iff  close[t] < L.price  and  L confirmed at bar <= t  and  state == bullish
then state := bearish (or "transition", depending on convention)
```
Parameters: swing length `n`, which swing counts (strict "last HL before the final HH" vs "any recent swing"), close vs wick, optional displacement. LuxAlgo notes that looser swing choices signal earlier but yield more false alarms, that a lone CHoCH "fails often", and that most frameworks wait for follow-through (a lower high, then a with-trend break). No failure rate is given.

Package definition (per source): bullish CHoCH requires `s3 > s1 > s0 > s2`, i.e. the second low `s2` undercut the first `s0` (a lower low) and then price took out the intervening high. That is a 4-swing pattern. It is a different, later-triggered event than LuxAlgo's "first break against trend", and it shares the look-ahead and backdating issues described in section 4.

**Mechanism.** The break of the protected swing is the first sign that one side's control has failed; often coincides with stop runs. Mechanism strength moderate-weak: it is a reversal signal, and reversals are the hardest to predict.

**Evidence.** None for the label itself. Osler (2000) supports the idea that levels bounce more than chance, i.e. a level *break* against the bounce expectation is informative, but that is inference rather than a test.

**Pitfalls.** High false-positive rate by the vendor's own admission; the definition depends on state, so errors compound (a wrong state makes a later BOS look like CHoCH); naming overlap with MSS; definitional split between "first break against the trend" and the package's 4-swing pattern.

**Scores.** P=5: used as the main reversal trigger in most SMC curricula. E=2: no tests; reversal calls are weaker than continuation calls. D=3: causal but heavily convention-dependent. F=4: needed as a transition event, but expect low base rate and noisy labels. Composite 3.35, tier B.

---

## 6. MSS (market structure shift)

**Definition.** ICT's term for a structure break that signals a reversal; in practice either a synonym for CHoCH or a stricter version: a counter-trend close beyond a swing, with displacement, typically right after a liquidity sweep of the trend's extreme.

**Causal rule (strict version).**
```
MSS_bear at t iff
   (a) a sweep of a prior swing high occurred within the last k bars (wick above it, then back below)   [liquidity file overlaps]
   (b) close[t] < protected swing low L                                                                   [= CHoCH]
   (c) displacement at the breaking candle(s): body >= m*ATR and/or leaves a fair value gap               [section 11]
```
Parameters: `n`, `k`, `m`, FVG requirement. LuxAlgo's library page says terminology is not standardized; some use MSS = CHoCH, others reserve MSS for the stricter signal, and LuxAlgo's SMC documentation (as reported by a search snippet that I did not open) separates them by requiring a close break and a specific displacement threshold. The LuxAlgo blog states there is no universal rule that MSS is short-term and CHoCH long-term (search snippet, page not opened).

**Mechanism.** Combines stop run (liquidity grab), structural break and impulsive follow-through. Plausible as a narrative of "stops are triggered, then price reverses with force", but each component is a separate claim.

**Evidence.** None. Practitioner definitions only (educational/vendor material).

**Pitfalls.** The label is a conjunction of three discretionary parts with free thresholds: strongly overfit-prone; vague naming makes comparing results across sources impossible; double counts CHoCH, sweep and displacement. For modelling it is better represented as the product of three separate neurons than as one.

**Scores.** P=4: heavily used in ICT-branded content, though conceptually a variant of CHoCH. E=1: nothing beyond marketing and anecdote. D=3: definable, but several free parameters. F=3: useful as a conjunction feature, redundant with its components. Composite 2.60, tier C.

---

## 7. Strong vs weak highs/lows

**Definition.** A "strong" swing low (in an uptrend) is the one that produced a break of structure, so it is expected to hold; a "weak" high is one that failed to break structure, so it is expected to be taken out. LuxAlgo's SMC script draws "Strong/Weak High/Low" trailing extremes (inferred from common indicator layouts; the page I opened does not explain the logic, so treat the rule below as my reconstruction).

**Causal rule (reconstruction).**
```
bullish state: trailing_low = the swing low that preceded the last BOS_bull (strong low); trailing_high = current highest high since that BOS (weak high until broken)
bearish state: mirror
strong level broken (close beyond) => CHoCH / state change
```
All inputs are causal; labels flip at BOS/CHoCH events.

**Mechanism.** "Protected" swing = the origin of the break; if it fails, the thesis is invalidated. This is stop-placement logic more than a predictive effect. Strength weak as a predictor.

**Evidence.** None. The theory reduces to "price tends to continue in the direction of the break", i.e. the BOS claim.

**Pitfalls.** Almost fully redundant with the structure state plus the BOS/CHoCH protected level; hindsight-prone when people label strong/weak by what later happened ("it held, so it was strong"). Do not label by outcome.

**Scores.** P=3: standard vocabulary but secondary to BOS/CHoCH. E=1: no evidence. D=2: depends on a discretionary rule and loses causality when judged by outcome. F=2: redundant with structure state and protected level; compute as a feature (distance to protected level) rather than a neuron. Composite 1.90, tier C.

---

## 8. Dealing range

**Definition.** The range between the most recent significant swing high and swing low, with a midpoint "equilibrium" (50%) splitting premium (above) from discount (below).

**Causal rule.**
```
range_high = last confirmed swing high that bounds the current leg (e.g. the extreme that preceded the last CHoCH/BOS)
range_low  = last confirmed swing low  that bounds it
eq = (range_high + range_low)/2
position = (close - range_low) / (range_high - range_low)       # 0..1; >0.5 premium
retrace fib levels: 0.382, 0.5, 0.618 of the leg  (package: smc.retracements returns CurrentRetracement% and DeepestRetracement% from the last swing)
```
Parameters: which swings define the range (inherits all swing-selection ambiguity), whether to extend the range when price makes a new extreme (causal if only extended on close/high beyond). The `smartmoneyconcepts` package exposes `retracements(ohlc, swing_highs_lows)`; it inherits the swing-lag issue.

**Mechanism.** "Buy in discount, sell in premium": mean-reversion within a range and favourable risk-reward for entries. The structural logic is fair (better entry price), but there is no market-microstructure source for 50% being special. Osler's paper mentions the "50 percent rule" and 38.2/61.8% retracements as technical conventions; I did not find a test result for them in the portions I read.

**Evidence.** None for the equilibrium level. Round-number/level evidence from Osler is about specific price levels, not fractions of a range.

**Pitfalls.** Range boundaries are swing-dependent and change with scale; a continuous variable (`position`) is better than the premium/discount flag; correlated with RSI-like oscillators and with distance from VWAP/session open.

**Scores.** P=4: premium/discount is in many frameworks, especially for entry filtering. E=2: no direct evidence; indirect mean-reversion arguments. D=3: causal once swings fixed; boundary selection discretionary. F=3: useful continuous context, especially for entry risk-reward; not a stand-alone signal. Composite 2.90, tier B.

---

## 9. HTF bias alignment (multi-timeframe)

**Definition.** Take the structure state (section 2) on H4/H1 and require or weight alignment with M15/M5/M1 events (e.g. only longs on M5 BOS when H1 state is bullish).

**Causal rule.**
```
htf_bar(t) = the last COMPLETED HTF bar whose close time <= t       # never the forming bar
htf_state(t) = structure_state computed on HTF bars only up to htf_bar(t)
aligned(t) = sign(ltf_event) == sign(htf_state(t))
```
Parameters: HTF choice, pivot `n_htf`. Lag: one full HTF bar plus `n_htf` HTF bars of pivot confirmation (for H4, n=2: 8+ hours). In data terms, build HTF bars from Dukascopy ticks with a fixed session/timezone convention and shift by one bar before joining.

**Mechanism.** Larger-horizon trend as a conditioning variable; consistent with the finding that returns persist at medium horizons (Moskowitz et al.: 1-12 months, across currencies among other assets) and with the standard practice of trading with the higher-timeframe trend. Moderate, but the documented persistence is at much lower frequency than H4/H1.

**Evidence.** Moskowitz et al. 2012 (abstract only; monthly horizons); Neely et al. 2009 (FX trend rules decayed); nothing on intraday HTF/LTF swing alignment.

**Pitfalls.** The most common implementation bug is joining the *forming* HTF bar (or the HTF bar labelled by its open time) to lower-timeframe rows, which leaks the HTF close/high/low into earlier M5 rows. Another: HTF swing confirmation lag means the HTF bias flips well after the turn. Alignment reduces the sample size and can look like a free win in a backtest when it is actually look-ahead.

**Scores.** P=5: top-down bias is the first step of nearly every SMC/ICT process. E=3: trend persistence is documented at long horizons; mapping to H4/H1 -> M5 is untested. D=4: crisp, causal if completed bars only. F=4: likely the single best gating context for entries; treat as an input to the model (or one neuron), not a standalone edge. Composite 3.90, tier A.

---

## 10. (Related) Retest of broken structure level

Not scored separately: the pullback to the broken level after a BOS is an entry heuristic that belongs with order blocks/FVG, so it is deferred to those files. The structural precondition (a break and a defined level) is in sections 4 and 5.

---

## 11. Displacement (qualifier of valid breaks)

**Definition.** An impulsive move, usually large-bodied candle(s) with little overlap, often leaving a fair value gap, which ICT treats as evidence of institutional intent and as what makes a structure break "valid".

**Causal rule.**
```
body[t] = |close - open|
disp_candle(t)  iff  body[t] >= m * ATR(L)[t-1]          # ATR measured up to the previous bar to avoid including the current range
                     and (close-open) has the break direction
                     and body/range >= 0.6..0.7            # little wick
disp_move(t)    iff  sum of same-direction body over last j bars >= M * ATR  OR  FVG formed within last j bars
valid_break(t)  iff  BOS/CHoCH at t and disp within window [t-j, t]
```
Parameters: `m` (commonly 1.5-2), ATR length `L`, body/range ratio, `j`. Confirmation lag: none; evaluated at bar close. LuxAlgo's CHoCH page recommends a body close beyond the swing, "ideally with displacement", as the usual filter against noise and stop runs, and states that displacement is part of the stronger MSS reading but does not define it numerically.

**Mechanism.** Large directional bars indicate aggressive order flow (market orders, stop triggers) and volatility clustering; short-horizon momentum after large returns is a standard microstructure motif. Osler's result, that moves in the 15 minutes after crossing round numbers are larger than after arbitrary levels, is consistent with stop-triggered cascades, but is about level crossings rather than candle size.

**Evidence.** None for "displacement" as defined by ICT. Volatility persistence in FX is well known, but I did not source a paper in this pass; I will not cite one.

**Pitfalls.** Ratio-to-ATR is endogenous to the volatility regime; session effects (London open, NFP, FOMC) generate displacement without any "structure" meaning; the news-bar spike inflates it; with bid/ask data, spread widening at illiquid times creates fake large bodies (compute on mid, check spread). Overlaps with FVG (displacement is the cause of most FVGs) and with BOS (nearly every BOS candle is bigger than average).

**Scores.** P=4: nearly mandatory in ICT-flavoured models, optional in plain BOS/CHoCH. E=2: no direct test; plausible volatility/momentum mechanisms. D=4: ATR-ratio definition is crisp and causal, with 2-3 parameters. F=4: continuous (body/ATR) and gives a quality score for breaks; low cost, likely to separate real breaks from noise breaks. Composite 3.40, tier A.

---

## Implications for the concept-bottleneck model

### Which concepts should be neurons (supervised)

Candidates with a discrete, mostly crisp, causal rule and decent scores:

1. **Structure state (bullish/bearish/range)** at the primary entry timeframe, and the same at H1/H4 (as separate neurons or separate inputs). Highest value and cheap to label.
2. **BOS event** (bull/bear), close-based, with a displacement-quality score as a separate continuous neuron.
3. **CHoCH event** (bull/bear). Expect a low base rate, so use class weighting or a "recent CHoCH within k bars" soft label.
4. **Displacement** (continuous body/ATR plus binary).
5. **HTF alignment** (a derived neuron: sign agreement between LTF event and HTF state).

### Which should be inputs/features rather than neurons

- Swing pivot flags (raw), distance to last confirmed swing high/low in ATR units, bars since last swing, `n` as multi-scale versions (n=2, 5, 10...). These are measurements the network can use directly; supervising them as concepts adds little.
- Dealing-range position (continuous 0-1), retracement %, distance to protected level (replaces "strong/weak" as a neuron).
- MSS: do not make it a neuron; the network can form it from CHoCH x sweep x displacement. Its labels are the least reproducible.
- Strong/weak high/low: input only.

### Dependency order (computation DAG)

```
OHLC (mid, + spread) -> ATR
  -> swing pivots (confirmed at t, n_int and n_ext; HTF versions from completed HTF bars)
     -> structure state (per scale/timeframe)
        -> BOS / CHoCH events (need state + last relevant swing + close)
           -> displacement flag (independent of swings; joins at the break)
           -> validated BOS/CHoCH (optional MSS conjunction, needs liquidity sweep from another file)
        -> dealing range / retracement position
     -> HTF alignment (needs HTF state shifted by one completed bar)
```

### Look-ahead traps (the main risk in this scope)

1. **Pivot stamping.** Features and labels must be stamped at the confirmation bar `c+n`, not the pivot bar `c`. A model that sees "swing high at bar c" in row `c` has the future. (LuxAlgo and a TradingView writeup describe the same issue.)
2. **`smartmoneyconcepts.bos_choch` outputs are not causal.** Per the source: break index is found by forward scan, the signal needs a later swing to be confirmed, and the result is written at the earlier swing's index. Use the package only as a reference or a sanity check; write your own incremental detector and unit-test that truncating the series at any `t` gives the same output at `t` as the full run (the "prefix invariance" test).
3. **Alternation/cleanup passes over the whole series** (as in the package's swing filter) can delete or move earlier pivots after the fact. Do the cleanup incrementally.
4. **HTF bar joins.** Use only completed HTF bars; align by close time, then shift. A forming H1/H4 bar leaks its high/low/close into M5 rows.
5. **Current-leg trailing extremes** (zigzag, strong/weak "trailing high", dealing-range high) change until confirmed; only use them as live state and do not train on retrospective versions.
6. **Outcome-based labels** ("strong low" = the one that held; "valid CHoCH" = the one followed by a reversal) smuggle in the target. Define concept labels from price at or before `t` only; keep outcomes separate as the prediction target.
7. **ATR/volatility at `t`** should exclude the current bar when it is used to qualify that same bar's break (otherwise a displacement bar partly sets its own threshold).
8. **Bid/ask data.** Build structure on mids (or consistently on bid or ask), and decide up front whether a break needs the ask to cross (for longs) or the bid (for shorts); spread widening at rollover/news produces fake pivots and breaks. Note also that bid/ask-side break asymmetry is a live-trading fill issue even if labels use mid.
9. **Parameter selection on the full sample** (n, k, m) is itself a form of leakage; choose them on a training window and freeze.

### Open questions for the user (to settle before building labels)

- Close-based or wick-based breaks as the default (changes event frequency substantially)?
- Which swing counts as "relevant" for BOS/CHoCH: last confirmed pivot, or the swing that set the last extreme (strict protected level)?
- Is the CHoCH label allowed to flip the structure state immediately, or only after follow-through (a "transition" state)?
- Which scale pairs define internal vs external at M5 (e.g. n=3 vs n=15), and should the external scale come from H1 instead?
- Evidence gap: nothing here tests structure labels directly on EURUSD. The decisive test is empirical on the user's own tick data: forward-return/expected-excursion conditional on each label versus matched random controls, with spread included. Osler's design (published levels versus 10,000 random level sets, bounce frequency) is a good template for that test.
