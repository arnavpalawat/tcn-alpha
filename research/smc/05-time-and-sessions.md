# 05 - Time and sessions

Scope: ICT killzones, Asian range, session opens, Silver Bullet, midnight/8:30 opens, macros, weekly profiles, true day/week opens, high-impact news, and the 4pm fix / 5pm NY rollover. Scored per `RUBRIC.md` (EURUSD intraday and scalping, Dukascopy bid/ask ticks, live trading, concept-bottleneck model).

Composite = 0.20 P + 0.30 E + 0.25 D + 0.25 F. Tiers: S >= 4.0, A 3.4-3.99, B 2.8-3.39, C < 2.8.

## Reading guide (important)

This area splits into two kinds of claim, and the evidence is very different for each:

1. **"Volatility, volume and spread depend on the time of day and on scheduled news."** This is well documented in the academic literature (Andersen & Bollerslev; Ito & Hashimoto; Chaboud et al.; Evans on the WMR fix). It is the strongest evidence in the whole SMC project.
2. **"Price does something *directional* inside ICT's windows"** (London sweeps the Asian range, Tuesday makes the weekly low, macros deliver price, Silver Bullet FVGs work). I found **no independent statistical evidence** for any of these. All sources are indicator descriptions, course pages, and blogs. One source (eltraderfinanciado) says outright that ICT's models "have no audited public statistics". Higher volatility in a window does not imply predictable direction.

So the scores reward time as a **volatility/liquidity/cost regime feature**, not as a directional signal.

Source-quality note: pages I opened and relied on are linked inline. Several pages surfaced in search (the CME article "When FX futures pause", the NBER pages for Andersen-Bollerslev and Ito-Yamada, the LSEG WMR factsheet, FCA Occasional Paper 46) were **not opened** (timeouts or HTTP 403), so they are not cited as evidence. Facts marked "(general knowledge)" come from my own background knowledge, not from a fetched source, and should be verified before they are hard-coded.

## Summary table

| Concept | P | E | D | F | Composite | Tier |
|---|---|---|---|---|---|---|
| Killzones as session/volatility windows (Asian, London, NY AM, London close, NY PM) | 5 | 4 | 5 | 4 | 4.45 | S |
| Session opens (London ~07:00/08:00 local, NY 08:00 / 08:30 data) as liquidity-ramp events | 4 | 4 | 5 | 4 | 4.25 | S |
| High-impact news (NFP, CPI, FOMC, ECB) as volatility and cost regime / blackout | 3 | 4 | 4 | 5 | 4.05 | S |
| Asian range (and its sweep) | 5 | 2 | 5 | 4 | 3.85 | A |
| 5pm NY rollover spread blowout | 2 | 3 | 5 | 5 | 3.80 | A |
| Midnight open and 8:30 open (reference prices) | 4 | 2 | 5 | 3 | 3.40 | A |
| WM/Reuters 4pm London fix (non-ICT, month-end effects) | 1 | 4 | 5 | 3 | 3.40 | A |
| Hour-of-day return / order-flow seasonality (non-ICT; Breedon & Ranaldo) | 1 | 3 | 5 | 3 | 3.10 | B |
| True day / true week open | 3 | 2 | 4 | 3 | 2.95 | B |
| Silver Bullet windows (03-04, 10-11, 14-15 NY) | 4 | 2 | 4 | 2 | 2.90 | B |
| ICT macros (e.g. 09:50-10:10, 10:50-11:10 NY) | 3 | 1 | 4 | 2 | 2.40 | C |
| Weekly profiles (Tuesday/Wednesday makes the weekly high/low) | 4 | 1 | 2 | 2 | 2.10 | C |

Composite checks: 1.00+1.20+1.25+1.00=4.45; 0.80+1.20+1.25+1.00=4.25; 0.60+1.20+1.00+1.25=4.05; 1.00+0.60+1.25+1.00=3.85; 0.40+0.90+1.25+1.25=3.80; 0.80+0.60+1.25+0.75=3.40; 0.20+1.20+1.25+0.75=3.40; 0.20+0.90+1.25+0.75=3.10; 0.60+0.60+1.00+0.75=2.95; 0.80+0.60+1.00+0.50=2.90; 0.60+0.30+1.00+0.50=2.40; 0.80+0.30+0.50+0.50=2.10.

## The clock: how ICT windows map to UTC (shared by every section)

ICT defines everything on the **America/New_York** clock (a point several sources make: [LuxAlgo killzones](https://www.luxalgo.com/library/concept/killzones.md), [eltraderfinanciado](https://www.eltraderfinanciado.com/en/blog/ict-killzones)). Dukascopy data is UTC, so each window moves in UTC when the US changes clocks.

| Window (NY time) | UTC in NY winter (EST, UTC-5) | UTC in NY summer (EDT, UTC-4) |
|---|---|---|
| Asian KZ 20:00-00:00 | 01:00-05:00 | 00:00-04:00 |
| London KZ 02:00-05:00 | 07:00-10:00 | 06:00-09:00 |
| NY AM KZ 07:00-10:00 (or 08:30-11:00) | 12:00-15:00 (13:30-16:00) | 11:00-14:00 (12:30-15:00) |
| London close KZ 10:00-12:00 | 15:00-17:00 | 14:00-16:00 |
| NY PM KZ 13:30-16:00 | 18:30-21:00 | 17:30-20:00 |
| Midnight open 00:00 | 05:00 | 04:00 |
| 8:30 data release | 13:30 | 12:30 |
| FX day roll 17:00 | 22:00 | 21:00 |

(UTC mappings are arithmetic; the NY-clock window definitions come from the two sources above, and they themselves disagree by 30-90 minutes between versions.)

DST traps (general knowledge, verify against the tz database, do not hard-code):
- The US switches on the second Sunday of March and the first Sunday of November. The EU/UK switches on the last Sunday of March and the last Sunday of October. For roughly 2-3 weeks in March and 1-2 weeks in Oct/Nov the NY-London offset is **4 hours instead of 5**.
- During those weeks a NY-clock "London killzone" starts at 06:00 UTC when London is on GMT, i.e. it sits one hour earlier relative to London's own 08:00 open than it does the rest of the year. Whether the *real* liquidity peak follows the London clock or the NY clock is a testable question, not an assumption. US data releases follow the NY clock; London/Frankfurt opens follow European clocks. Japan has no DST.
- The 17:00 NY FX day roll and the Sunday open follow the NY clock (22:00 UTC summer, 21:00 UTC winter).
- [eltraderfinanciado](https://www.eltraderfinanciado.com/en/blog/ict-killzones) makes the same recommendation: always convert from New York time.

---

## 1. Killzones as session/volatility windows

**Definition.** Fixed daily windows (NY time) in which ICT says institutional activity concentrates: Asian ~20:00-00:00, London open 02:00-05:00, NY AM 07:00-10:00 (index-futures variant 08:30-11:00), London close 10:00-12:00, NY PM 13:30-16:00. Hours conflict by source; [LuxAlgo](https://www.luxalgo.com/library/concept/killzones.md) says boundaries vary 30-90 minutes and that Asian is "about 8-10 pm" in one place and 20:00-00:00 in another.

**Causal rule.**
```
ny = ts_utc.tz_convert("America/New_York")        # DST-correct, never fixed UTC offsets
minute_of_day = ny.hour*60 + ny.minute
in_kz[k] = start_k <= minute_of_day < end_k        # half-open; Asian wraps midnight
# features: one-hot kz id, minutes since kz start, minutes to kz end
```
Parameters: window boundaries (pick one table and freeze it before looking at results). Confirmation lag: none, since the clock is known ahead of time.

**Mechanism.** Strong for *activity*, weak for *direction*. Liquidity and information flow follow business hours: regional dealers wake up, and trading concentrates in the Tokyo-London and London-New York overlaps ([Ito & Hashimoto](https://ideas.repec.org/a/eee/jjieco/v20y2006i4p637-664.html)). US scheduled releases at 08:30 NY land inside the NY AM killzone. There is no clear mechanism for a *directional* bias from the clock alone.

**Evidence.**
- [Andersen & Bollerslev 1998](https://www.kellogg.northwestern.edu/academics-research/research/detail/1998/deutsche-mark-dollar-volatility-intraday-activity-patterns-macroeconomic-announcements/) (abstract opened only): five-minute DM/USD returns; intraday activity patterns, announcements and volatility persistence together account for a substantial fraction of return variability. I could not open the full text, so I do not quote effect sizes.
- [Ito & Hashimoto 2006](https://ideas.repec.org/a/eee/jjieco/v20y2006i4p637-664.html) (abstract opened): EBS data for USD/JPY and EUR/USD; U-shaped intraday pattern in deals, price changes and volatility for Tokyo and London participants but not New York; volatility and activity are positively correlated; **spread is negatively correlated with activity** (busy means tight).
- [Chaboud, Chernenko & Wright 2007](https://www.federalreserve.gov/pubs/ifdp/2007/903/default.htm): one-minute EBS EUR/USD volume; intraday volume reflects both macro news and institutional factors; UK holidays sharply cut volume even for non-UK dealers (so London hours matter structurally).
- Killzones as *predictive of direction*: no evidence. The [LuxAlgo page](https://www.luxalgo.com/library/concept/killzones.md) offers no statistics and tells the reader to test on their own instrument; [eltraderfinanciado](https://www.eltraderfinanciado.com/en/blog/ict-killzones) cites Andersen & Bollerslev for the volatility concentration and says higher volatility does not mean predictable direction.

**Do the killzones line up with documented peaks?** Partly, and loosely. London open and the London/NY overlap are consistent with the documented activity peaks. The NY AM window contains the 08:30 releases. The "Asian" killzone (20:00-00:00 NY) is, in UTC terms, 00:00-05:00, i.e. Tokyo/Sydney hours, the quiet part of the day for EURUSD, and the "London close" window overlaps the late-London/early-NY period that includes the 4pm London fix. Peaks are not exactly aligned to ICT's hour boundaries; the data-driven approach (see Implications) is to measure EURUSD tick-count, range and spread by UTC minute-of-day and compare, rather than trust the boundaries.

**Pitfalls.** Fixed-UTC implementations break twice a year. Overlapping, inconsistent definitions across sources. Killzone membership is highly collinear with hour-of-day, so the neuron adds little beyond a cyclical time encoding unless it is used as a *label* for a human-interpretable concept. Risk of reading "volatile window" as "directional window".

**Scores.** P5: ICT/SMC practice is organised around these windows. E4: the volatility/volume/spread seasonality is well documented, but directional claims are not. D5: a pure clock function, causal, parameter-light apart from boundaries. F4: high-signal as a volatility/cost regime context on EURUSD, partly redundant with a cyclical hour-of-day feature. Composite 4.45, tier S.

---

## 2. Session opens (London, NY) as liquidity-ramp events

**Definition.** The moments at which a regional dealer pool becomes active: London ~08:00 local (about 07:00 UTC in summer, 08:00 UTC in winter, general knowledge), NY ~08:00 with 08:30 releases. ICT also marks the London and NY "open" prices as references.

**Causal rule.**
```
open_london = first completed 1-min bar at/after London 08:00 Europe/London   # clock is DST-aware per region
open_ny     = first bar at/after 08:00 America/New_York
feat: minutes_since_open, return_since_open, range_since_open (all use bars <= now)
```
Confirmation lag: none.

**Mechanism.** Participants entering the market after a quiet period trade more, widen/tighten quotes, and information accumulated overnight is incorporated. Ito & Hashimoto attribute concentration at overlaps to heterogeneous expectations across regions ("the next region waking up").

**Evidence.** Same as section 1 ([Ito & Hashimoto](https://ideas.repec.org/a/eee/jjieco/v20y2006i4p637-664.html), [Chaboud et al.](https://www.federalreserve.gov/pubs/ifdp/2007/903/default.htm), [Andersen & Bollerslev](https://www.kellogg.northwestern.edu/academics-research/research/detail/1998/deutsche-mark-dollar-volatility-intraday-activity-patterns-macroeconomic-announcements/)). ICT's claim that the London open "frequently" sets the day's high or low is stated without a frequency in [LuxAlgo](https://www.luxalgo.com/library/concept/killzones.md); no study found.

**Pitfalls.** Using the NY clock for London opens (see DST trap above). Heavy overlap with killzones and with news at 08:30 NY.

**Scores.** P4: central to session-based ICT narratives. E4: activity ramps at opens are documented; direction is not. D5: crisp and causal. F4: useful for volatility/spread regime and as an anchor for return-since-open features. Composite 4.25, tier S.

---

## 3. High-impact news (NFP, CPI, FOMC, ECB)

**Definition.** Scheduled macro releases (US NFP, CPI, FOMC at 14:00 NY with press conference, ECB decision and press conference; times are general knowledge, not from fetched sources, verify per event). ICT treats 08:30 NY as an anchor and says to be wary of news; many practitioners avoid or exploit them.

**Causal rule.**
```
calendar = external table (event_time_utc, impact, currency)      # known before the event
t_to_next = min(event_time - now for events >= now)               # >= 0
t_since   = now - max(event_time for events <= now)
blackout  = (-W_pre <= now - event_time <= +W_post)               # e.g. W_pre=2..5min, W_post=5..30min per event class
```
Only schedule info is used, so it is causal as long as the calendar is point-in-time (no revised timestamps). Caveat: surprise values must **not** be used as features before release.

**Mechanism.** Strong. Dealers withdraw or widen quotes before the release, information arrives in a burst, and volume and volatility spike. Spreads widen and slippage increases.

**Evidence.**
- [Chaboud et al.](https://www.federalreserve.gov/pubs/ifdp/2007/903/default.htm): trading volume picks up sharply in the minutes after US announcements, even when the number matches expectations; for one release at one-second frequency price jumps first on little volume, then volume and volatility surge about 15 seconds later (a two-stage reaction). Implication: the first moments are not reliably tradable.
- [Andersen & Bollerslev](https://www.kellogg.northwestern.edu/academics-research/research/detail/1998/deutsche-mark-dollar-volatility-intraday-activity-patterns-macroeconomic-announcements/): announcements are a distinct component of return variability.
- Broker/vendor magnitudes are **anecdotal and mutually inconsistent**: my search returned claims such as EURUSD spreads going from ~0.05 to 1+ pips ([FXStreet education](https://www.fxstreet.com/education/heres-how-spread-widening-affects-your-trades-201910031242) when I opened it contained no EURUSD numbers at all; it is a BDSwiss promotional piece), and NFP blowouts of "about 12 pips" from FXNX (not opened). Treat all of these as unverified; measure from Dukascopy ticks instead.

**Pitfalls.** Calendar data quality and timestamps (DST, revised times); multiple events at once (08:30 NY plus 10:00 NY releases); backtests assuming fills at quoted prices around releases; Dukascopy historical quotes are not the same as what a live broker fills at during a spike.

**Scores.** P3: acknowledged by ICT but not core. E4: volatility/volume reaction to announcements is well established (spread magnitudes are not). D4: causal given a point-in-time calendar, which is an external dependency. F5: the single best filter for avoiding the worst execution conditions in live scalping. Composite 4.05, tier S.

---

## 4. Asian range (and its sweep)

**Definition.** High and low of the Asian session (ICT: ~20:00-00:00 NY; other versions go to 05:00 or use a longer Tokyo window), treated as a liquidity pool that London is expected to sweep ("Judas swing") before the real move.

**Causal rule.**
```
ar_high/ar_low = max/min of bid (or mid) over [20:00, 00:00) NY, finalised at 00:00 NY
# before finalisation, only use running high/low (a repaint-prone value if used as "the range")
sweep_up   = after finalisation, high > ar_high         (event, not a prediction)
sweep_down = low < ar_low
close_back = sweep and close returns inside the range within N bars    # N, a free parameter
```
Parameters: window bounds, bid vs mid, N. Lag: none for the range after 00:00; the "Judas" label needs a reversal and so has a confirmation lag.

**Mechanism.** Plausible: quiet Asia compresses price into a range with stops just outside it; London's liquidity can push through. Weakly supported: low Tokyo-hour activity is documented ([Ito & Hashimoto](https://ideas.repec.org/a/eee/jjieco/v20y2006i4p637-664.html) found the Tokyo U-shape, but the EURUSD pair is thin during that window), while the "sweep then reverse" behaviour has no study I could find.

**Evidence.** None found for the sweep-and-reverse claim. Sources describing the Judas swing ([LuxAlgo time anchors](https://www.luxalgo.com/library/concept/ict-time-anchors/), search results from TradingView/TMGM/innercircletrader) are educational; one noted sources disagree on how often it occurs and that a breakout without reversal is not automatically a Judas swing, which makes it unfalsifiable as stated.

**Pitfalls.** Range is not known until the window closes; "sweep" is almost always eventually true for any range if the window is long enough (price crosses a boundary of a small range often), so base rates must be computed against random-range controls. Boundaries differ by source. Overlaps with liquidity-pool/equal-highs concepts in other files.

**Scores.** P5: Asian range is in almost every ICT day-trading model. E2: mechanism plausible, no independent test. D5: crisp and causal after the window closes. F4: a clean level feature and a volatility-compression indicator even if the sweep story fails. Composite 3.85, tier A.

---

## 5. 5pm NY rollover spread blowout

**Definition.** Around 17:00 NY (21:00-22:00 UTC), when the FX trade date rolls, liquidity providers thin out and EURUSD quoted spreads widen sharply for several minutes.

**Causal rule.**
```
roll_utc = 17:00 America/New_York converted to UTC (DST-aware)
rollover_window = [roll_utc - a, roll_utc + b]      # start with a=2min, b=20min, then fit to data
feat: spread_now / rolling_median_spread(prev 60 min, excluding window); is_rollover
```
Better: derive the window empirically from Dukascopy tick spreads per day, not from blog numbers.

**Mechanism.** Moderate. Bank desks reduce risk into book close and pricing engines widen. Magnitudes are not established.

**Evidence.** Quantitatively weak and I flag it as anecdotal. The [FXNX article](https://fxnx.com/en/blog/spread-widening-rollover-hourly-cost-pattern-measured), titled "measured", states 0.2 pips baseline rising to 2.5-5.0 pips at 17:00-17:05 EST, but names **no dataset, sample or method**, its decay curve is schematic, and its own figures are internally inconsistent (4-16x of 0.2 pips is 0.8-3.2 pips, not 2.5-5.0). A CME article surfaced in search as describing 17:00 NY as an administrative, low-liquidity hour, but I could not open it, so it is not used as evidence. Reported magnitudes in other results ranged from 1-3 pips to 15-40 pips, a spread so wide it shows they are broker-specific. Dukascopy's own ticks can settle this.

**Pitfalls.** Dukascopy bid/ask may show a different (usually smaller or different shaped) blowout than a retail broker. Fixed UTC time breaks across DST. A model trained on mid-prices will mis-price entries in this window. Last Friday and holidays have different behaviour.

**Scores.** P2: ICT cares about the 17:00 day boundary and midnight, not the spread. E3: the mechanism is plausible and widely reported, but the numbers I could verify are not rigorous. D5: crisp. F5: essential for a live-trading cost model and for excluding invalid labels. Composite 3.80, tier A.

---

## 6. Midnight open and 8:30 open (reference prices)

**Definition.** Midnight open = price at 00:00 NY, the start of ICT's "true day". 8:30 open = price at 08:30 NY, one hour before the 9:30 equities open, coinciding with high-impact US releases ([LuxAlgo time anchors](https://www.luxalgo.com/library/concept/ict-time-anchors/), which says this is "an expectation, not a certainty").

**Causal rule.**
```
midnight_open = mid of first tick at/after 00:00 America/New_York
open_0830     = mid of first tick at/after 08:30 America/New_York
bias_feat     = (mid - midnight_open) / ATR ; side = sign(...)   # "buy below / sell above the open"
```
Lag: none.

**Mechanism.** Weak for midnight (no fixing, no dealer boundary, no scheduled flow at 00:00 NY for EURUSD). Moderate for 8:30 because releases land there ([Chaboud et al.](https://www.federalreserve.gov/pubs/ifdp/2007/903/default.htm)), though the effect comes from the release, not the open price.

**Evidence.** None for the "above/below the open" premium-discount claim. LuxAlgo shows no backtests or sample sizes.

**Pitfalls.** Any open price is a trivially available anchor, so apparent respect for it can come from mean reversion in noise; needs a random-anchor control. Midnight NY is arbitrary compared with the 17:00 NY roll or 00:00 UTC bar boundaries.

**Scores.** P4: very commonly drawn. E2: no independent test. D5: crisp. F3: usable context, probably redundant with distance from session open and from the daily open. Composite 3.40, tier A (borderline).

---

## 7. WM/Reuters 4pm London fix (non-ICT, but a documented time effect)

**Definition.** Benchmark rate set from trades in a one-minute window around 16:00 London time ([Evans 2017](https://mpra.ub.uni-muenchen.de/81583/1/MPRA_paper_81583.pdf)). Clients' hedging orders targeting the Fix create flow concentrated before and at it, especially at month-end. ICT does not prominently feature it.

**Causal rule.**
```
fix_t = 16:00 Europe/London (DST-aware; 16:00 UTC winter, 15:00 UTC summer, general knowledge)
window = [fix_t - 30m, fix_t + 30m] ; is_month_end = last trading day of month
feat: minutes_to_fix, is_month_end, is_fix_window
```
Do not use post-fix return as a feature for the pre-fix period; use the schedule only.

**Mechanism.** Hedgers' Fix orders imply concentrated, price-insensitive flow.

**Evidence (strong).** [Evans (JBF, forthcoming; MPRA version)](https://mpra.ub.uni-muenchen.de/81583/1/MPRA_paper_81583.pdf): decade of tick data on 21 currency pairs; atypically large pre-Fix price changes appear in all 21 pairs and every year, especially on the last trading day of the month; pre- and post-Fix price changes are significantly negatively correlated across 18 currencies, and "large enough to support economically attractive trading strategies" at the time; Evans also notes trading volume and liquidity 4:00-5:00pm are comparable to the hours before, so it is not a closing price. This is a documented effect, though banks have been fined for manipulation around the fix and the sample largely predates the 2015 reform (the reform's effect I could not verify; the Ito & Yamada NBER paper returned 403).

**Pitfalls.** Effect size may have shrunk after reforms and regulatory attention; documented pre-fix timing is for 2007-2016-ish data. Overlaps the "London close" killzone window.

**Scores.** P1: not part of ICT. E4: a documented, large-sample, time-of-day microstructure effect, though possibly diminished. D5: crisp. F3: useful as a month-end flag and reversal context, limited for M1-M5 entries. Composite 3.40, tier A.

---

## 8. Hour-of-day return / order-flow seasonality (non-ICT)

**Definition.** Currencies tend to weaken during their own local trading hours; the effect appears in order flow too ([Breedon & Ranaldo, SNB WP 2011-04](https://www.snb.ch/en/publications/research/working-papers/2011/working_paper_2011_04)). For EUR/USD the authors say a simple strategy based on it could be profitable.

**Causal rule.** Feature = hour-of-day (UTC) cyclical encoding or signed expected-return by hour estimated on training data only, with walk-forward re-estimation.

**Mechanism.** Home-hours net buying of foreign currency by local participants, supported by order-flow data.

**Evidence.** Abstract-level only (I did not open the full text); ten years of high-frequency data and EBS flows. I could not verify transaction-cost-adjusted profitability, and EURUSD spreads in the relevant hours matter a great deal for any scalper.

**Pitfalls.** Instability across regimes and since 2007; effect sizes likely below spread after costs at M1-M5.

**Scores.** P1: not ICT. E3: peer-reviewed but abstract-level and possibly dated. D5: pure clock. F3: a mild drift prior; useful as a feature, not a standalone edge. Composite 3.10, tier B.

---

## 9. True day / true week open

**Definition.** ICT's "true day" begins at the NY midnight open ([LuxAlgo](https://www.luxalgo.com/library/concept/ict-time-anchors/)); the true week opens Sunday evening / Monday. Prices relative to these are read as premium/discount. The rest of the industry commonly uses 17:00 NY (week and day roll). Weekly-open definitions vary and I did not find an authoritative one.

**Causal rule.**
```
day_open  = mid at 00:00 NY (see section 6)
week_open = mid of first tick after the Sunday FX open (17:00 NY, 21:00 or 22:00 UTC) ; alt: Monday 00:00 NY
dist_wo = (mid - week_open) / weekly_ATR
```
Lag: none. The Sunday-open gap makes the first tick price sensitive to the spread at the open.

**Mechanism / Evidence.** Weak and no study. Only the weekend gap/liquidity at the Sunday open is a real mechanism, and it is a data artefact concern more than an alpha one.

**Pitfalls.** Many definitions (Sunday 17:00 NY vs Monday 00:00 NY vs Monday 00:00 UTC); Dukascopy daily and weekly bar alignment must be checked rather than assumed; thin first ticks.

**Scores.** P3: used for higher-timeframe bias but less central. E2: nothing independent. D4: crisp once a definition is frozen. F3: a context feature for H4/H1 bias. Composite 2.95, tier B.

---

## 10. Silver Bullet windows

**Definition.** One-hour NY windows (03:00-04:00, 10:00-11:00, 14:00-15:00 NY, per [eltraderfinanciado](https://www.eltraderfinanciado.com/en/blog/ict-killzones)) in which ICT trades a fair value gap setup toward the next liquidity target. In NY-clock terms the windows are fixed; in UTC they move with US DST. (One search snippet claimed the London window shifts to 02-03 in summer; I could not verify that and it contradicts the NY-clock definition.)

**Causal rule.** Time gate only: `in_window = minute_of_day in [180,240) | [600,660) | [840,900)` on the NY clock. The actual setup (FVG, target) is covered in the FVG file, not here.

**Mechanism.** The windows are subsets of the NY AM killzone / London killzone and so inherit their volatility. The 10:00-11:00 window also covers the 10:00 NY US data releases and the 09:50-10:10 "macro". The 14:00-15:00 window covers FOMC at 14:00 NY (general knowledge) on meeting days. So much of the apparent effect can be explained by news, not ICT timing.

**Evidence.** [eltraderfinanciado](https://www.eltraderfinanciado.com/en/blog/ict-killzones): ICT's models, Silver Bullet included, "have no audited public statistics". That page also reports an Opening-range-breakout comparison (original: 24% win rate, +0.13 R before costs; independent cost-inclusive replication on Nasdaq CFDs: ~+0.002 R), a cautionary analogy that time-window claims can vanish after costs. Both numbers are the page's claims, I did not verify the original studies.

**Pitfalls.** Overlap with killzone, news and macro features (collinearity). The three windows are hand-picked after the fact. Selecting windows from backtest results introduces multiple-testing bias.

**Scores.** P4: widely taught. E2: no audited statistics, only the shared volatility evidence. D4: the window is crisp, the trade rule is not. F2: largely redundant with killzone and hour features. Composite 2.90, tier B.

---

## 11. ICT macros

**Definition.** ~20-30 minute windows around fixed times (most quoted: 09:50-10:10 and 10:50-11:10 NY; fuller lists add 02:33-03:00 and 04:03-04:30 London, 08:50-09:10, 11:50-12:10, 13:10-13:40, 15:15-15:45) in which price is said to "take liquidity or fill an imbalance" ([LuxAlgo macros](https://www.luxalgo.com/library/concept/ict-macros.md)).

**Causal rule.** `in_macro = minute_of_day in list` on NY clock. Lag none. The list itself is the free parameter.

**Mechanism.** The premise of a delivery algorithm running at fixed times "cannot be verified from public information", no exchange documents it, and mundane explanations exist: 10:00 ET US data, hourly execution cadences, round-time option/futures flows ([LuxAlgo macros](https://www.luxalgo.com/library/concept/ict-macros.md)). The page says the times are "borrowed, not native" and may not transfer to FX.

**Evidence.** None. The source itself calls them testable, not proven, and advises comparing with matched control windows.

**Pitfalls.** List varies between sources, so the window set is a tunable hyperparameter; 09:50-10:10 sits on the 10:00 NY data releases; very short windows against M1 noise; high risk of data-snooping.

**Scores.** P3: used by a subset of ICT traders. E1: no evidence and the source says so. D4: crisp as a clock, ambiguous as a list. F2: little non-redundant signal on EURUSD. Composite 2.40, tier C.

---

## 12. Weekly profiles (Tuesday/Wednesday makes the weekly high/low)

**Definition.** Classification of each week by the weekday on which its high and low form (e.g. "Classic Tuesday low", "Monday high of the week"), used as a probabilistic map for which day to expect the extreme ([TradingView ICT Weekly Profiles](https://www.tradingview.com/script/y32L6YvN/), educational pages in search results). My attempt to read [innercircletrader.net's weekly range profile page](https://innercircletrader.net/id/tutorial/ict-weekly-range-profiles/) returned mostly course advertising and truncated text, with no statistics.

**Causal rule.** Hindsight-only as a label: the week's extreme day is not known until the week closes. A causal use is a prior:
```
p_extreme_day[d] = empirical freq (rolling, from past weeks only) of weekly high/low occurring on weekday d
feat: weekday one-hot, running_week_high_day, running_week_low_day, whether current day has made a new weekly extreme so far
```
Confirmation lag: until at least a later day prints, "Tuesday low" is unconfirmable.

**Mechanism.** Weak. Pre-event positioning and mid-week data (e.g. NFP on Friday, FOMC mid-week) could plausibly concentrate extremes, but nothing in the sources demonstrates it.

**Evidence.** I found **no published, out-of-sample EURUSD study** of weekday extremes; the only supportive material is indicator listings and educational pages, and one noted that profiles are "a probability map, not a guaranteed script". The proper test is trivial: label each EURUSD week by the day of its high and low and compare against 1/5 per weekday (note that the baseline is not uniform: Monday and Friday are short days at the week edges and Monday-open and Friday-close effects exist, so use a random-walk simulation baseline).

**Pitfalls.** Look-ahead if used as a feature on the same week; Friday and Monday have structurally different ranges; Sunday session ticks belong to Monday or not depending on the rollover convention; with ~52 weeks a year and 10 classes the sample is tiny, so profile counts are very noisy.

**Scores.** P4: extensively taught. E1: no study found. D2: the label needs the full week, so only a probabilistic prior is causal. F2: weekday-of-week features are cheap, but the profile concept adds little. Composite 2.10, tier C.

---

## Implications for the concept-bottleneck model

**Time encoding.**
- Always convert Dukascopy UTC timestamps to `America/New_York` (and `Europe/London` for London-open features) with a tz database (e.g. `zoneinfo`), never with fixed hour offsets. Store the raw UTC timestamp as the key and derive all session features from it.
- Encode time as: cyclical `sin/cos` of minute-of-day in NY time and in UTC (the model can then learn which clock matters), day-of-week, minutes-since/to the next window boundary, and one-hot killzone id. Keep UTC minute-of-day as well: the DST-gap weeks (US on DST, EU not) are the natural experiment for the question "do activity peaks follow NY or London clocks?".
- Concept neurons suitable for supervision from rule-based labels: `in_killzone[k]` (S-tier, trivial), `minutes_since_session_open`, `asian_range_{high,low,width}` and `asian_range_swept`, `time_to_news`/`in_news_blackout`, `rollover_window`. Lower priority: Silver Bullet, macro, weekly profile (C/B tier; add only as cheap binary flags to test whether they carry information beyond the killzone).
- Treat concept labels like "Judas swing" or "weekly profile" as relying on future information; build them with their confirmation lag and mask them until confirmed.

**DST-correct timestamping with Dukascopy UTC.**
- Dukascopy ticks are UTC; check how daily/weekly aggregates are cut (do not assume midnight-NY or 17:00-NY alignment; verify on the data). Build your own M1/M5/H1/H4 bars from ticks so that day and week boundaries are explicit (e.g. 17:00 NY roll).
- Test: for each year, assert that the 17:00-NY spread spike, measured from the ticks, occurs at 21:00 UTC in summer and 22:00 UTC in winter. This both validates the timestamps and replaces the blog numbers for the rollover effect with measured ones. The same check for the 08:30 NY release (12:30 vs 13:30 UTC) and the London open validates the calendar.
- Watch the UK/EU vs US DST gap weeks as a special case flag, and the holiday calendars (UK holidays cut volume even for non-UK dealers, [Chaboud et al.](https://www.federalreserve.gov/pubs/ifdp/2007/903/default.htm)).

**News-blackout filters.**
- Use a point-in-time economic calendar. Tiered blackout windows (e.g. a few minutes before to tens of minutes after NFP, CPI, FOMC, ECB), calibrated from your own Dukascopy tick data (spread and range multiples), not from broker figures. [Chaboud et al.](https://www.federalreserve.gov/pubs/ifdp/2007/903/default.htm) shows a two-stage reaction (price jump first, volume 15 seconds later), so an M1-bar-based filter is too coarse for the first seconds; use ticks.
- Apply the blackout both at training (exclude or tag labels from windows where spread/slippage make fills unrealistic) and live (no new entries). Include `time_to_next_event` and `time_since_event` as features so the model can learn post-news conditions, with surprise values excluded.
- Note that two of the three Silver Bullet windows and the 09:50-10:10 macro overlap scheduled releases (10:00 NY data, FOMC at 14:00 NY on meeting days), so any apparent edge in those windows has to be tested with news days removed.

**Which windows are worth scalping given spreads.**
- Evidence supports that spreads are tightest when activity is highest ([Ito & Hashimoto](https://ideas.repec.org/a/eee/jjieco/v20y2006i4p637-664.html): spread negatively correlated with activity), i.e. London open through the London/NY overlap. So the London killzone, the London/NY overlap, and the NY AM killzone *outside news blackouts* are the natural scalping candidates. The 20:00-00:00 NY "Asian" window and the rollover hour are the weakest for scalping: low activity and widest, least stable spreads.
- I cannot give hour-by-hour EURUSD spread numbers from sources I verified. The only hourly numbers I opened (FXNX) have no stated method. Compute the EURUSD spread profile by UTC minute-of-day from the Dukascopy bid/ask itself (median, 90th percentile, per DST regime), then compute the expected move per window divided by median spread to rank windows by cost-adjusted opportunity. This is the experiment the scoring in this file defers to.
- Remember Dukascopy's quote spread is not the live fill cost: add a slippage model that widens at news, rollover and low-liquidity times.

**Open questions for the user (to settle before building the detectors).**
1. Which killzone table to freeze (ICT-NY: London 02-05, NY AM 07-10 vs 08:30-11, London close 10-12)? Sources conflict by 30-90 minutes.
2. Is the NY clock or the London clock the anchor for London-open features during the DST-gap weeks?
3. Is a news calendar source available (point-in-time), and which events count as high-impact?
4. Should the Asian range use 20:00-00:00 NY or a longer window?
