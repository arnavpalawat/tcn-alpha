# 02 - Liquidity concepts (SMC/ICT)

Scope: BSL/SSL, equal highs/lows, previous day/week/month levels, session highs/lows, sweeps vs breakouts, Turtle Soup, inducement, Judas swing, round numbers, liquidity voids, plus one added concept (unswept-level state / draw on liquidity).
Scoring follows `RUBRIC.md` (composite = 0.20P + 0.30E + 0.25D + 0.25F; S >= 4.0, A 3.4-3.99, B 2.8-3.39, C < 2.8).

## Reading guide: what the evidence base actually is

- **Strong, primary:** Carol Osler's Federal Reserve Bank of New York work on FX order clustering and price cascades (data from 1996-2000, DM/yen/pound; one dealing bank for the order data). This is the only rigorous support for the *mechanism* behind "liquidity" in FX.
- **Indirect:** Kavajecz & Odders-White (RFS 2004) link support/resistance to limit-order-book depth peaks (equities; I could only read the abstract).
- **Weak/vendor:** the "backtest" pages for London breakout, sweep strategies and false-break reversals are all published by platforms that sell backtesting. They disagree with each other. Treated as anecdote-plus.
- **Null evidence:** one independent, un-peer-reviewed arXiv falsification study on MNQ futures found no gross edge in Asia-session sweep ("liquidity grab") reversals.
- **Nothing found:** I found no peer-reviewed study testing PDH/PDL breakouts or ICT-style sweep/inducement/Judas swing in FX. I say so under each concept.
- **ICT primary sources:** ICT's own material is video and not fetchable here. Definitions of ICT terms come from secondary explainers (LuxAlgo, TMGM and others); where they differ, I note it.

## Summary table

| Concept | P | E | D | F | Composite | Tier |
|---|---|---|---|---|---|---|
| Round numbers / big figures (00 and 50 levels, stop zone just beyond) | 3 | 4 | 5 | 4 | 4.05 | S |
| Previous day/week/month highs and lows (PDH/PDL, PWH/PWL, PMH/PML) | 5 | 3 | 5 | 4 | 4.15 | S |
| Session highs/lows (Asia/London/NY) | 5 | 2 | 4 | 4 | 3.60 | A |
| BSL / SSL (generic resting-liquidity pools) | 5 | 3 | 3 | 4 | 3.65 | A |
| Unswept-level state / draw on liquidity (added) | 5 | 2 | 4 | 4 | 3.60 | A |
| Sweep vs genuine breakout (wick sweep, close-through, multi-bar) | 5 | 2 | 3 | 4 | 3.35 | B |
| Equal highs / equal lows (EQH/EQL) | 5 | 2 | 3 | 3 | 3.10 | B |
| Turtle Soup (failed N-bar channel breakout) | 3 | 2 | 4 | 3 | 2.95 | B |
| Judas swing | 4 | 1 | 3 | 3 | 2.60 | C |
| Liquidity voids | 3 | 1 | 4 | 2 | 2.40 | C |
| Inducement | 4 | 1 | 2 | 2 | 2.10 | C |

Composites: round numbers 0.6+1.2+1.25+1.0 = 4.05; PDH/PDL 1.0+0.9+1.25+1.0 = 4.15; session 1.0+0.6+1.0+1.0 = 3.60; BSL/SSL 1.0+0.9+0.75+1.0 = 3.65; unswept state 1.0+0.6+1.0+1.0 = 3.60; sweep 1.0+0.6+0.75+1.0 = 3.35; EQH/EQL 1.0+0.6+0.75+0.75 = 3.10; Turtle Soup 0.6+0.6+1.0+0.75 = 2.95; Judas 0.8+0.3+0.75+0.75 = 2.60; voids 0.6+0.3+1.0+0.5 = 2.40; inducement 0.8+0.3+0.5+0.5 = 2.10.

Key sources opened for this file:
- Osler, "Currency Orders and Exchange-Rate Dynamics" (FRBNY SR 125, 2001; J. Finance 2003): https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr125.html
- Osler, "Stop-Loss Orders and Price Cascades in Currency Markets" (FRBNY SR 150, 2002): https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr150.html
- Osler, "Support for Resistance" (FRBNY Economic Policy Review, July 2000): https://resources.newyorkfed.org/medialibrary/media/research/epr/00v06n2/0007osle.pdf
- Kavajecz, "Technical Analysis and Liquidity Provision" (RFS 2004; abstract only): https://ideas.repec.org/a/oup/rfinst/v17y2004i4p1043-1071.html
- Mesfin, "Structural Limits of OHLCV-Based Intraday Momentum Signals in MNQ Futures" (arXiv, 2026, independent researcher, not peer reviewed): https://arxiv.org/pdf/2605.04004
- joshyattridge/smart-money-concepts (README and `smc.py` source): https://github.com/joshyattridge/smart-money-concepts and https://raw.githubusercontent.com/joshyattridge/smart-money-concepts/master/smartmoneyconcepts/smc.py
- Backtrex London breakout EURUSD (vendor): https://backtrex.com/en/backtests/london-breakout-eur-usd
- Backtrex liquidity sweep backtest (vendor): https://backtrex.com/en/blog/liquidity-sweep-strategy-backtest-results
- Trader's Second Brain London false-break reversal (vendor): https://traderssecondbrain.com/strategies/london-breakout-false-break-reversal
- LuxAlgo concept pages (secondary, no statistics): https://www.luxalgo.com/library/concept/judas-swing.md and https://www.luxalgo.com/library/concept/turtle-soup.md

---

## 1. Buy-side and sell-side liquidity (BSL / SSL)

**Definition.** BSL = resting buy orders (stop-loss buys of shorts, breakout buy stops) sitting above a price level such as a swing high; SSL = resting sell orders below a swing low. "Liquidity" in SMC means a pool of orders the market may be drawn to.

**Causal rule.** BSL/SSL is a *category*, not a detector. Operationalize as the union of concrete level types in the sections below (swing pivots, EQH/EQL, PDH/PDL, session extremes, round numbers). Each level has: side (BSL if above price, SSL if below), price, creation time (when it became *knowable*), and state (unswept / swept at t). A swing high at bar i with k right-side confirmation bars is knowable only at bar i+k, so `created_at = i+k` (confirmation lag = k bars). Never assign `created_at = i`.

**Mechanism.** Stop-loss buy orders sit above the market for short positions and cluster just above round numbers; stop-loss sell orders sit below and cluster just below (Osler SR 125). Executed stops are positive-feedback trades, so reaching them can accelerate a move (SR 150). Strength: the stop-clustering mechanism has real order-book evidence (one bank, 1999-2000); the claim that *swing highs/lows* specifically hold stops is plausible but not documented in the sources I found.

**Evidence.** Osler SR 125 analyzed about 9,700 stop-loss and take-profit orders at one large dealing bank (Sep 1999-Apr 2000) and found requested execution rates strongly clustered at round numbers. Osler SR 150 found trends are unusually rapid after rates reach levels where stop-losses cluster, with effects significant for hours but not days. Kavajecz (RFS 2004) reports support/resistance levels coincide with peaks of limit-order-book depth (abstract only; I did not see the data section, and my recollection that it is NYSE equity data is unverified here). No study I found shows that arbitrary swing extremes in FX act as stop pools. Retail claims of "stop hunting" by dealers are largely anecdote; I did not find a primary source I could open on regulator findings, so I do not rely on that.

**Pitfalls.** (a) Pivot confirmation lag and repainting if pivots are labeled at the extreme bar. (b) "BSL/SSL everywhere" makes the label non-discriminating: almost every price is near some swing level. (c) Overlaps entirely with the level types below; as a standalone neuron it would be redundant.

**Scores.** P=5 (core vocabulary of every ICT setup). E=3 (stop-cluster mechanism is documented for round numbers, not for swings). D=3 (definable only through concrete level types, with pivot lag and parameter choices). F=4 (draw-on-liquidity context is useful at all timeframes, but only as the aggregate of concrete features). -> 3.65, **A**.

---

## 2. Equal highs / equal lows (EQH / EQL)

**Definition.** Two or more swing highs (lows) at nearly the same price, taken as an obvious stop pool just above (below).

**Causal rule.** Pivot: bar i is a swing high if `high[i] == max(high[i-L .. i+R])`, confirmed at bar i+R (lag R; use small R such as 2-5 on M15 for causal use). Group: a new confirmed swing high at price p joins an existing unswept group if `|p - level| <= tol`, where `tol = c * ATR(14)` at confirmation time (suggest c in 0.10-0.25; or a fixed 1-3 pips on EURUSD M15 as a baseline to compare). Require >= 2 members and a minimum separation of s bars (suggest s >= 5) so adjacent bars do not count as "equal". Level = max (EQH) or min (EQL) of members, since stops sit just beyond the outermost. Group becomes `swept` at the first bar whose high exceeds level + eps. Confirmation lag = R bars after the second pivot.

**Tolerance reality check.** The most-used open-source detector (joshyattridge `smartmoneyconcepts`) defines liquidity as "multiple highs within a small range of each other" with `range_percent=0.01`. Reading its source: the tolerance is `(max(high) - min(low)) * range_percent` over the **entire dataset**, so it uses future data; `Swept` and group `End` are computed by scanning future bars and written to earlier rows; and its swing pivots use a symmetric window of roughly 50 bars each side (stored on the earlier bar). It is not usable as-is for causal labels. Use it only as a naming convention.

**Mechanism.** Equal highs are visible to everyone, so stops and breakout orders probably accumulate just beyond them. Human-chosen round numbers have documented clustering; equal swing highs are a softer version of the same behavior. Strength: plausible, but not measured for swings.

**Evidence.** No academic study of EQH/EQL. The only sweep backtest found (Backtrex, vendor) does not define the tolerance ("not defined" on the page), reports EURUSD H1 PF 1.63 in kill zones, but omits spread/slippage. Treat as anecdote. Tolerance sensitivity is a known problem: results will vary strongly with `c`.

**Pitfalls.** Free parameters (L, R, c, s). Equal-high detection is highly dependent on timeframe: at M1 almost every high has a near twin. Overlap with simple swing-high level (EQH is just a swing high with count >= 2). Do not let the group "grow" backward: a group formed on future highs relabels history.

**Scores.** P=5 (taught as the primary liquidity target). E=2 (mechanism plausible; no study; vendor test lacks costs). D=3 (clean once tolerance is fixed, but tolerance and pivot lag are free parameters). F=3 (useful context; heavy overlap with swing-level features and sensitive to timeframe). -> 3.10, **B**.

---

## 3. Previous day / week / month highs and lows (PDH/PDL, PWH/PWL, PMH/PML)

**Definition.** The high and low of the prior completed day, week, or month, treated as liquidity pools and as reference levels.

**Causal rule.** At time t, `PDH(t) = max(high)` over the last *completed* daily candle, where the day boundary is fixed (suggest 17:00 New York, the FX rollover, for FX; also keep a 00:00 UTC variant as a comparison feature). PDH is known with zero lag once the day closes. Week: Sunday 17:00 NY to Friday 17:00 NY. Month: first to last trading day of calendar month. `swept(t)` = first bar after the level is established where `high > PDH` (wick) and a separate flag for `close > PDH`. Features: signed distance in ATR units, and bars-since-created. Never use the current day's running high/low as "previous".

**Mechanism.** Prior extremes are the levels most commonly referenced by traders, published by firms, and used for stop placement. Levels distributed by trading firms to customers are largely derived from prior price behavior and "more than 70 percent end in 0, and a full 96 percent end in either 0 or 5" (Osler 2000), so published levels also overlap with round numbers. Strength: moderate; the mechanism is "everyone watches it", which is self-referential but real.

**Evidence.** Osler (EPR 2000) tested daily support/resistance levels that six FX firms sent to customers (1996-98, DM/yen/pound, minute quotes). Exchange rates bounced off published levels 60.8% of the time versus 56.2% for arbitrary levels, with published levels beating arbitrary ones in all sixteen firm-currency pairs and significantly in most. That is evidence about *firm-published levels*, not PDH/PDL specifically, and the edge (about 4-5 percentage points of bounce frequency) is small and old; the paper itself does not demonstrate profitability after costs (it discusses transaction costs only as a caveat on other literature). I did not find any peer-reviewed study of PDH/PDL breakouts in FX. TradingView write-ups are anecdote. Not finding evidence is not evidence of absence, but treat edge as unproven.

**Pitfalls.** Day-boundary choice changes the level (17:00 NY vs 00:00 UTC); pick one and test sensitivity. DST shifts: use a timezone-aware boundary, not a fixed UTC offset. The in-progress period's high is a classic look-ahead bug. PDH/PDL on M1 are hit rarely per day, so labels are sparse. Overlap with session extremes (Asia high is often near the PDH region) and round numbers.

**Scores.** P=5 (nearly every ICT/SMC plan names PDH/PDL as targets). E=3 (indirect: prior-price-derived levels beat random by about 4 points of bounce frequency; no direct PDH test). D=5 (crisp, parameter-light, causal at once; only the day boundary is a choice). F=4 (cheap, non-redundant context at H1-M5, directly usable as input features and as draw-on-liquidity targets). -> 4.15, **S**.

---

## 4. Session highs and lows (Asia / London / NY)

**Definition.** The high and low of a defined session window (Asia, London, New York), used as liquidity targets; the Asia range is the classic "box" that London sweeps.

**Causal rule.** Fixed windows in a DST-aware timezone, e.g. Asia 20:00-00:00 or 00:00-06:00 (conventions differ: ICT uses New York time; the Backtrex test used 00:00-06:00 UTC), London 02:00-05:00 NY killzone or 07:00-16:00 London local, NY 07:00-10:00 NY killzone. While the session is open, its running high/low is *provisional*. The **final** session high/low is knowable at session close. Use `session_high_final` only after close; use running extremes as separate, clearly named features. `swept` = first later bar breaching it.

**Mechanism.** Low-liquidity Asia ranges concentrate stops and breakout orders; the London open brings volume that can run both sides. Strength: plausible; the "false breakout" version is essentially the sweep mechanism applied to a time-defined range.

**Evidence.** Mixed and mostly low-quality:
- Backtrex plain London breakout on EURUSD H1, 2016-2026: Asian-range close breakout in 07:00-10:00 UTC, fixed 35-pip stop/70-pip target, 1,230 trades, 36.3% win rate, PF 0.87, -28% total return; no spread or slippage modeled, so real results would be worse. This says the *continuation* breakout has no edge.
- Trader's Second Brain tested the fade (false-break reversal) from a YouTube video: GBP/JPY 3 years, 283 trades, PF 0.93, net loss; 11 of 12 markets lost over three years, with GBP/USD at -$17.6k and only AUD/JPY positive. Vendor page, partially gated, tested 41 rule variants (overfitting risk).
- Backtrex's sweep strategy page reports PF 1.63 on EURUSD H1 in kill zones only and 1.21 without the filter, with no cost modeling.
- Mesfin (arXiv, independent): on MNQ futures, 6,442 Asia-session "liquidity grabs" (piercing the session extreme then closing back inside). Fading them: mean net -2.20 points, T=-14.12; trading with the grab: -1.80 points, T=-13.24; gross directional content only 0.20-0.80 points, below friction. Different instrument and costs, but the cleanest independent test and it is a null.
Overall: a session extreme is a clear reference level, but there is no credible evidence that trading the sweep of it is profitable.

**Pitfalls.** DST and session-definition ambiguity (ICT, FX dealers and vendors use different windows). Using the session's *final* high before the session ends (look-ahead). Range-size dependence: very narrow Asia ranges give many false breaks (practitioner claim, unverified). Overlap with PDH/PDL, with Judas swing, and with time-of-day effects (volatility seasonality is not sweep-specific).

**Scores.** P=5 (central to ICT daily templates). E=2 (mechanism plausible; only null or vendor evidence on tradability). D=4 (crisp once windows and timezone are fixed; DST and convention choices are the free parameters). F=4 (non-redundant time-structure context for M5-M15; level distance and swept flags are good inputs). -> 3.60, **A**.

---

## 5. Liquidity sweep vs genuine breakout (wick sweep, close-through, multi-bar sweeps)

**Definition.** A *sweep* is a price excursion beyond a known level followed by return inside it (stop run that fails); a *genuine breakout* holds beyond the level. The label can only be resolved after a hold/fail window.

**Causal rule.** Given level L (BSL), at bar t with `high[t] > L + eps` (eps >= spread-aware, e.g. 0.1 ATR or 0.5-1 pip):
- **Wick sweep**: `close[t] <= L` (same bar closes back). Known at close of bar t, lag 0 bars.
- **Close-through then failure (multi-bar sweep)**: `close[t] > L` and within N bars (suggest N in 1-6) a bar closes back below L (`close[t+j] < L`); the label is confirmed at bar t+j, lag j. Record `penetration depth` (in ATR) and `bars_beyond`.
- **Genuine breakout**: no close back inside within N bars; label confirmed at bar t+N (lag N, so it is a *past* label unless used only at t+N).
- Optionally require displacement away (a body >= x ATR in the opposite direction) as an extra confirmation; adds lag and parameters.
Assign labels at confirmation time, never back to bar t. For live use the model must predict "sweep vs breakout" *at bar t* from features, with the rule above as the *delayed* training target.

**Mechanism.** Stop orders beyond a level trigger as price crosses, creating a burst of aggressive flow; once exhausted, price can snap back (reversal) or continue as the burst feeds a cascade (momentum). Osler SR 150 shows both in aggregate: moves are unusually rapid after crossing stop clusters (cascade), while take-profit orders cause reflection at the same round numbers (SR 125). So the same level can produce either; the sweep-vs-breakout distinction is exactly what is uncertain at the moment of penetration. Strength: mechanism real, outcome not predictable from the level alone.

**Evidence.**
- Osler SR 150: after crossing round numbers, FX moved on average 0.061% in the next 15 minutes for DM, versus 0.054% after arbitrary numbers, with round-number moves larger in 51 of 58 ten-day intervals. Significant, but about 0.007 percentage points (under 1 pip on EURUSD) of excess move; economic edge unproven.
- Mesfin (arXiv MNQ): 6,442 Asia-session pierce-and-close-back events show no tradable edge in either direction after friction. Also: ORB pullback entries had an 80.7% stop-out rate, "predominantly identifying reversals of breakout attempts" (their words), i.e. many breakouts fail, but not exploitably after costs.
- Backtrex sweep strategy (vendor): needs a 3-pip penetration, a displacement candle (body >= 70% of range) within 2 candles, FVG retest entry, kill-zone filter; reports PF 1.63 (EURUSD H1, 743 trades) but no costs modeled; PF falls to 1.21 without the time filter. Treat as unverified. Its own conclusion that sweeps continue in strong trends matches TradingView script warnings.
- No peer-reviewed false-breakout study in FX found.

**Pitfalls.** The label is retrospective: classifying "sweep" requires future bars (the N-bar window). Any feature computed on the swept-bar's full OHLC (e.g. its close or its wick ratio) before that bar closes is look-ahead. Parameter sensitivity: eps, N, displacement threshold each change base rates heavily. Heavy overlap with Turtle Soup, Judas swing and inducement (they are all sweep + timing/context variants).

**Scores.** P=5 (the central ICT event: raid then reversal). E=2 (mechanism documented, but excess move tiny and independent test null). D=3 (definable, but label needs a confirmation window and several parameters). F=4 (best supervised-label candidate for a neuron: high base rate, timeframe-flexible, distinguishes regimes). -> 3.35, **B**.

---

## 6. Turtle Soup (failed channel breakout)

**Definition.** Fade a new N-day extreme that fails: from Raschke and Connors, *Street Smarts* (1995), a counter to the Turtle 20-day breakout; SMC traders reuse the name for a sweep followed by reclaim.

**Causal rule (classic, daily bars; per the LuxAlgo summary, not the book).** Buy setup: today's low is a new 20-day low and the previous 20-day low was at least 4 sessions earlier (other secondary sources say 3; verify against the book). Entry: buy stop just above the prior 20-day low (so it only triggers if price reclaims). Stop: below the new low. "Plus One": allow the entry to carry one more session. Sell side mirrors. The entry stop order is placed using only past data; the age filter uses only past bars. For intraday, replace days with N bars (N=20 to 96 on M15) and treat the "age" rule as a minimum bars-since-extreme.

**Mechanism.** Channel-breakout traders enter on N-bar extremes and place stops back inside; failed breakouts trap them. Strength: plausible, regime-dependent (works in ranges, fails in trends - stated qualitatively by LuxAlgo, no data).

**Evidence.** I found no quantitative evidence; LuxAlgo's page itself reports no win rates, returns or samples. Exact rule parameters in the secondary sources conflict. The 1995 parameters are widely published, so decay is likely (LuxAlgo's own caveat).

**Pitfalls.** Parameter set (N, age) fixed by convention, not tested. Reduces to "sweep of the N-bar extreme and fail", so overlaps almost entirely with concept 5 applied to a Donchian level.

**Scores.** P=3 (named in SMC circles but less central than sweeps in general). E=2 (plausible mechanism; no data found). D=4 (rule-based, explicit, causal in its classic form). F=3 (can serve as one specific sweep variant, but redundant with sweep label). -> 2.95, **B**.

---

## 7. Inducement

**Definition.** A minor liquidity pool (e.g., a small pullback high/low) that "induces" traders to enter early before price takes it out and then reverses toward the real objective; also called a "trap".

**Causal rule.** No consensus rule. A candidate: within an active leg, the first internal swing (pullback pivot) before a higher-timeframe level is the "inducement"; it is "taken" when price wicks beyond that pivot. This requires (a) a swing structure (which has pivot lag), (b) a notion of "leg" and "real objective" that is defined in hindsight. Any detector will be a swing-sweep restricted to some structural context.

**Mechanism.** Same as concept 5 but at internal structure scale; the extra claim ("it is a trap placed by smart money") is a story, not a mechanism with data. Weak.

**Evidence.** None found. I did not locate a primary or empirical source I could open that defines inducement precisely; the only mention in my results was as a "related term" in a glossary entry without definition.

**Pitfalls.** Hindsight definition (the "real objective" is known only after the fact), very high parameter freedom, and heavy overlap with minor sweeps/internal structure.

**Scores.** P=4 (frequently cited as a confirmation step). E=1 (no evidence). D=2 (subjective; no stable rule). F=2 (would add noise; reduces to minor-pivot sweeps). -> 2.10, **C**.

---

## 8. Judas swing

**Definition.** ICT's name for an early false move in a session (London or New York open, relative to the midnight New York open) that runs stops before the day's real move in the opposite direction.

**Causal rule (from the LuxAlgo summary).** Reference levels: midnight NY open price, session open, prior day high/low, Asian extremes. In the London killzone (about 02:00-05:00 NY time, windows vary across ICT's teaching) look for a push through a marked level then a failure: rejection plus a break back through short-term structure with displacement. Direction label: bullish Judas = day's low printed early below the open; bearish = day's high printed early above it. Causal version: the day's high/low is only known at day end, so the *label* is retrospective; a real-time signal is "level swept in window and reclaimed within N bars" (concept 5 restricted to the session open window), with lag N.

**Mechanism.** Opening liquidity bursts plus pending orders around the open price can produce a spike then reversal. Strength: weak as a *predictive* claim; the pattern is described, not tested.

**Evidence.** No statistics on the source page ("provides no statistics, backtests, win rates, sample sizes, or empirical studies"); the page itself says many sessions trend without a false move. Related independent test: Asia-range liquidity-grab reversals on MNQ showed no tradable edge (Mesfin); the London false-break reversal on 12 markets lost money on 11 (Trader's Second Brain, vendor); plain London breakout on EURUSD was also unprofitable (Backtrex, vendor), so neither direction of the Asia-range break shows a robust edge in these tests. These are not tests of the exact ICT Judas definition.

**Pitfalls.** Hindsight labeling (day extreme), time-window ambiguity (2-5 vs 3-5:30 NY), midnight open depends on timezone/DST, overlaps with concepts 4 and 5.

**Scores.** P=4 (a headline ICT model). E=1 (no evidence; related tests are null). D=3 (definable as a sweep in a window, but the "day's real move" part is hindsight). F=3 (the time-of-day plus sweep features capture it without a special neuron). -> 2.60, **C**.

---

## 9. Round numbers / big figures

**Definition.** Price levels ending in 00 (the "big figure") and 50 (and, weaker, 20/80 or 10s), where orders cluster; for EURUSD at 4-5 decimal places, 1.1000, 1.1050 etc., plus the "stop zone" just beyond them.

**Causal rule.** Level grid `L_k = k * 0.0050` (50-pip spacing; 00 levels where k even). Features at time t: signed distance to nearest 00 and 50 levels in pips and ATR units; `crossed_round(t)` = price crossed a 00 level within the last m bars (crossing defined on bid or ask depending on order direction, see below); optional "stop zone" indicator `L +/- 5 to 10 pips` on the far side. All inputs are known at t with zero lag. Compare against a placebo grid (e.g. 17-pip spacing offset) to confirm any signal is not just a generic volatility artifact.

**Mechanism (strong).** Osler (SR 125) found requested execution rates strongly clustered at round numbers: about 8.7% of orders at levels ending 00 on average (uniform would be about 1%), then 50, then other 0s, then 5s, with no special clustering at 25/75. Take-profit orders cluster *at* the round number (9.3% of take-profit orders executed exactly at 00 vs 4.4% for stop-losses), while stop-loss buys cluster just *above* and sell stops just *below* round numbers. Hence two predictions: reversal at round numbers (take-profits absorbing flow) and momentum after crossing (stop cascades). This is the best-documented microstructure mechanism in this entire topic.

**Evidence.**
- Osler SR 125 (https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr125.html): about 9,700 orders, one large dealing bank, Sep 1999-Apr 2000; clustering rejected vs uniform at better than 0.01% (Anderson-Darling).
- Osler SR 150: after crossing a round number, 15-minute moves exceeded those after arbitrary numbers (DM: 0.061% vs 0.054%; larger in 51 of 58 ten-day intervals); effects significant for hours but not days. Sample: DM, yen, pound, New York hours, Jan 1996-Apr 1998. The paper uses minute quotes, not ticks.
- Osler EPR 2000: published levels (70%+ ending in 0, 96% in 0 or 5) bounced 60.8% vs 56.2% for random levels.
- Round-number clustering generally (Harris 1991 and later literature) shows up in search results, but I did not open those papers and do not rely on them.
**Caveats.** Data are about 25 years old, from DM/yen/pound, before e-trading and large retail/algo participation; effect sizes are tiny (under one pip excess move over 15 minutes), so after costs the *standalone* edge is unproven; replication on EURUSD tick data is exactly what this project can do. The 2001 euro-dollar orders in SR 125 are a small part of the sample. No claim here is about SMC-specific constructs.

**Pitfalls.** Spacing choice (00 vs 50 vs 20/80); an effect measured on quotes may differ on executable bid/ask; look-ahead if "crossing" uses a bar's close before it is complete; confounds with prior-day levels and published levels (which themselves cluster at round numbers). Round numbers are mostly absent from classical SMC teaching (ICT uses "quarterly theory"/00 and 50 levels as "institutional reference points" in some material I could not open), so this is partly an *add-on* from the academic literature.

**Scores.** P=3 (used as confluence, not as the core). E=4 (documented in primary studies with clear mechanism; dated and single-bank). D=5 (crisp, zero-lag, parameter-light). F=4 (high-signal, non-redundant, testable on tick data; the only liquidity feature with order-flow evidence). -> 4.05, **S**.

---

## 10. Liquidity voids

**Definition.** A price region traversed rapidly with little overlap/trading (one-sided impulsive candles), expected to be "revisited" to fill. Related to fair value gaps/imbalances, which are covered in another file.

**Causal rule.** A void is an impulse where consecutive candles have bodies >= x ATR in one direction and little overlap of ranges; void zone = [low of first candle, high of last candle] (up-move). Confirmed at the close of the last impulse candle (lag = impulse length). `filled(t)` = price re-enters the zone; `fill_fraction` tracks depth.

**Mechanism.** Gaps from aggressive flow leave unfilled orders and thin book; price often revisits. Strength: weak and mostly descriptive; "mean reversion into thin areas" is not shown by any study I found.

**Evidence.** None found. No academic or independent test. The order-book depth work (Kavajecz) concerns depth peaks, not voids.

**Pitfalls.** Overlaps almost entirely with FVG and displacement concepts; threshold-dependent; on H1+ an "unfilled void" can persist indefinitely, which makes any unconditional "fill" label look-ahead-prone (conditioning on eventually filled).

**Scores.** P=3 (secondary concept vs FVG). E=1 (no evidence). D=4 (crisp once thresholds are chosen). F=2 (redundant with FVG/displacement features). -> 2.40, **C**.

---

## 11. Added: unswept-level state and draw on liquidity

**Definition.** The set of currently *unswept* liquidity levels above and below price, their distances, and which is nearest or most significant; used to guess where price is "drawn".

**Causal rule.** Maintain a registry of levels (PDH/PDL, PWH/PWL, session extremes, EQH/EQL, round numbers, confirmed swings), each with `created_at` (when knowable), `swept_at` (null until first breach), and attributes (type, age, timeframe). Per bar output: nearest unswept BSL and SSL distances (ATR units), counts within x ATR, age and type of each, and `time_since_last_sweep` per side. Strictly update with bar t's data after bar t closes; never prune a level based on a future sweep.

**Mechanism.** Directional hypothesis: price tends to move toward the nearest/biggest pool. That is a hypothesis with no direct tests I found, though stop-driven cascades (SR 150) and take-profit reflection at round numbers (SR 125) provide a mechanism for *reaction at* levels.

**Evidence.** None for "draw on liquidity" as a directional predictor. Mesfin's MNQ study and vendor EURUSD backtests are the nearest tests and are null or weak. The idea is an engineered feature, not a documented effect.

**Pitfalls.** The registry is the classic look-ahead trap (see below); "unswept" status survives only until swept, so conditioning on "still unswept now" is fine, but on "will be swept" is not. Level proliferation: many levels make distance features degenerate.

**Scores.** P=5 (the backbone of ICT target selection). E=2 (no direct evidence; component mechanisms partly documented). D=4 (fully causal if the registry rules above are respected). F=4 (compact state features suit the network and are far less redundant than separate detectors). -> 3.60, **A**.

---

## Implications for the concept-bottleneck model

**Neurons (supervised concept outputs).**
1. **Sweep outcome neurons.** `wick_sweep_BSL/SSL` (confirmed at bar close), `multi_bar_sweep` (confirmed with lag j), and `held_breakout` (confirmed with lag N). These are the highest-value concepts in this file (P=5) and are inherently *labels derived from a future window*, so they are good supervised targets but only if the model predicts them from information up to t (or if labels are shifted so each label becomes visible only at its confirmation time).
2. **Round-number reaction neuron.** `at_big_figure` / `crossed_round_recent`. Its inputs are deterministic, so it works better as an engineered input than a learned neuron; use a neuron only if you want the network to learn the *reaction* (reversal vs momentum) at that level.
3. **EQH/EQL present-and-unswept.** A neuron with a causal tolerance; keep one tolerance regime, or two (tight/loose) to expose sensitivity.

**Inputs (deterministic features, not neurons).**
- PDH/PDL/PWH/PWL/PMH/PML distances (ATR units), swept flags (wick and close), age.
- Session extremes (final vs running as separate columns), time-since-session-open, session id.
- Round-number distances to nearest 00 and 50, and a placebo grid for ablation.
- Unswept-level registry summaries (nearest BSL/SSL distance, counts).
These are crisp (D>=4) and cheaper as inputs than supervised neurons; supervising them adds nothing.

**Drop or defer (score C).** Inducement (no rule), Judas swing (as a separate neuron: redundant with `session id x sweep`), liquidity voids (overlaps FVG/displacement; revisit in the FVG file). If kept, derive them from the sweep neurons rather than adding labels.

**How tick bid/ask helps sweep detection.**
- Stop-loss *sell* orders are plausibly triggered by the **bid**, stop-loss *buy* orders by the **ask** (my inference from how dealer quotes work; Osler's EPR 2000 test likewise tests support against the bid and resistance against the ask). A bar built from mid or from bid only will mislabel sweeps: an SSL sweep should be tested on bid lows, a BSL sweep on ask highs.
- Dukascopy bid/ask lets you require penetration of level L by at least the *spread* plus a small buffer on the relevant side, avoiding spread-widening "sweeps" (wide spreads at rollover/news can make the ask print above a level while mid does not).
- Ticks give *time-in-excursion*: how many milliseconds/ticks beyond L before return, and tick count/volume burst. A sweep can last seconds on a 5-minute bar whose close is back inside; a close-based rule at M5 hides whether this was a stop cascade (fast, gappy: SR 150 describes execution as "gappy") or a slow grind.
- Ticks let you measure round-number *stop zones* directly: speed and size of the move in the 5-10 pips beyond 00 and 50 levels, comparing with a placebo grid. That replicates Osler's test with modern data.
- Honest limit: tick data contain quotes, not order books or actual stop orders. Dukascopy tick volume is not true market volume. You are inferring stops from price behavior, not observing them.

**Look-ahead traps (concrete).**
1. **Pivot confirmation:** a swing high needs R right-side bars. Label at i+R, not i. The open-source `smartmoneyconcepts` package labels at i, uses ~50 right bars, computes tolerance from the *whole dataset's* high-low range, and writes `Swept`/`End` from future scans to earlier rows. Do not use its liquidity output as labels without rewriting.
2. **Final vs running session/day extremes:** using the day's or session's final high at an earlier bar in that period.
3. **Sweep/breakout labels:** classification needs N future bars; the training target is fine, but any feature using those bars (or "this level was eventually swept") is leakage. Also leakage: conditioning on levels *that were eventually swept* when computing base rates (survivorship).
4. **Equal-high grouping:** re-grouping history when a third equal high appears relabels earlier rows; keep append-only registries.
5. **DST and day boundaries:** a fixed UTC offset shifts killzones by an hour twice a year; session labels must use timezone-aware timestamps.
6. **Resample leakage:** HTF levels (PDH/PWH) computed from a resampled series that includes the current partial bar. Use only completed higher-timeframe bars (shift by one).
7. **Cross-validation:** sweep events cluster in time (same news, same day); use purged/embargoed walk-forward splits, otherwise reported hit rates will be inflated. The only credible negative result here (Mesfin) used expanding-window walk-forward and costs; match that standard.
8. **Costs:** every vendor backtest above either omits spread and slippage or does not itemize it. At M1-M5 scalping, the measured excess move after a round-number crossing (under 1 pip over 15 minutes in Osler's 1996-98 data) is of the same order as realistic spread plus slippage. Evaluate gross vs net separately.

**Priority order for building.** (1) PDH/PDL/PWH/PWL/session levels as inputs; (2) round-number distance features and a placebo grid; (3) a bid/ask-aware wick-sweep label and a `held_breakout` label with fixed N; (4) the unswept-level registry; (5) EQH/EQL with one explicit tolerance; (6) the rest only if ablations show gain.

**Open questions for the user.** Which day boundary and timezone convention do you want canonical (17:00 NY rollover vs 00:00 UTC)? Is the sweep label allowed to be confirmed with lag N for supervision, or must the neuron's output be evaluable at the bar of penetration? Does "scalping on M1/M5" need a different sweep eps than "intraday on M15" (the spread-to-ATR ratio differs by roughly an order of magnitude)?
