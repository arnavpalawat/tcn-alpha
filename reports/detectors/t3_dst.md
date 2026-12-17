# T3 (DST) -- real-data evidence, Gate 1

Spec test T3 (docs/smc-spec.md section 6): "the measured 17:00-NY spread spike falls at 21:00 UTC in summer and
22:00 UTC in winter, every year. The 08:30 NY release lands at 12:30 / 13:30 UTC."

Data: OANDA EUR_USD S5 bid/ask candles, **2010-01 .. 2013-08 (44 months, 10.45 M S5 rows, 10.39 M in-session)**.
Development years only (2010-2021), read through `splits.guard(..., purpose="development")`. The download was still
running; later years are NOT covered (see Limits). Nothing under `data/` was written; no holdout/guard-ledger/trial-log
access.

## Verdicts

| Claim | Verdict | Key numbers |
|---|---|---|
| C1 Winter: spike at 22:00 UTC | **PASS** | 2010-13: 76 of 76 non-tied detectable days point to the 22:00 window, 0 contradictions (5 ties, all 2010). 2013: 47/47, median offset 0 min, pooled median peak at 22:00 (2.9 pips vs 1.4 baseline), p90 peak 22:00 |
| C2 Summer: spike at 21:00 UTC | **PASS for 2013; WEAK for 2010-12** | 2013: 83/87 days point to 21:00 (95.4%), 87/87 days show a 21:00-window spike, median offset 0 min, pooled median peak at 21:00 (5.4 pips vs 1.5), p90 peak 21:00. 2010-12: spike rarely resolvable (see below); where it is, 16/22 agree (6/6, 9/15, 1/1) with 4 contradictions in 2011 |
| C3 "every year" | **PARTIAL** | Winter holds in every year with a measurable spike. 2010-12 OANDA S5 close-spreads show a rollover spike on only 13/157, 30/172, 13/84 days (2013: 144/147), so the per-year claim is only testable from 2013 on this feed |
| C4 US/EU DST-gap weeks (US on DST, EU not) | **INCONCLUSIVE** | Expected 21:00 (NY clock). Detectable days: 8 point to 21:00, 8 to 22:00, 1 tie. 2013 (Mar 11-28): 7 vs 5, a 21:00-window spike exists on 10/12 days but a comparable bump at 21:55-22:00 exists on 11/12 |
| C5 08:30 NY release reaction at 12:30 (US summer) / 13:30 UTC (US winter) | **PASS** | 88 scheduled events (44 NFP, 44 CPI): 85/88 (96.6%) have the larger 3-minute move at the DST-correct time. Summer 57/59, winter 28/29. NFP 44/44; all 3 failures are CPI |
| C6 `SessionFeatures` `sess_in_rollover` and killzone boundaries line up | **PASS** | Flag bars close 20:55-21:10 UTC (summer, gap week) and 21:55-22:10 UTC (winter), covering the measured spike bar in all three weeks. All 5 killzone starts match NY wall-clock + 4h/5h. `sess_dst_gap` = 1 on 1439/1439 bars of the gap week and 0 in the summer and winter weeks. Caveat: the 16-minute flag covers only the first part of a roughly 1.5 h widening |

Overall T3: **PASS on the data that can resolve it (winter all years; summer 2013; news timing all years), with two
open items: (a) the spike is not measurable in 2010-12 S5 close-spreads for most days, (b) gap weeks are not cleanly
resolved.** Not a FAIL on any claim, and no evidence of a DST misalignment in `SessionFeatures`.

## Method

All times UTC. Regime from `qa.prepare` (same definition as the P0.6 spread profile in `data/spreads.py`): `summer` = US and
EU both on DST, `winter` = neither, `mixed` = only the US on DST (the DST-gap weeks). In `mixed` the US is always the one on DST
(March gap and Oct/Nov gap), so the NY-clock expectation is 21:00 UTC.
Only in-session candles (`~off_session`, D5 definition). Spread = `ask_c - bid_c` in pips (0.0001), the close spread of each S5
candle.

I did not reuse `spreads.build_profile` directly because it writes under `data/spreads/` (forbidden) and pools all dev years;
I reused `qa.prepare` (its regime/minute columns) and the same pooled-quantile idea.

1. **Pooled profile** (table A): per (year, regime, UTC minute) over a 18:00-01:00 window (+/-3 h around 21/22), pooled median
   and p90 of S5 spreads; spike minute = argmax of the pooled median (and p90). "Elevated window" = contiguous minutes within
   90 min of the peak with median >= max(1.25 x window baseline, baseline + 0.3 pip).
2. **Day-level A/B test** (table B, the main evidence): for each Monday-Friday UTC date with full coverage, take the maximum S5
   spread in window A = [20:55, 21:15) and window B = [21:55, 22:15). A day is "detectable" if max(A,B) >= max(3 pips, 2 x the day's
   18:00-01:00 median). A detectable day "points to" the window with the larger maximum (tie = equal). It is correct if it points
   to A when US DST is on, to B when off. This test has no free parameter that favours the hypothesis: the two windows are the
   only candidates. The spike minute inside the winning window is the S5 candle with the max spread.
   Sunday UTC dates (market-open indicative quotes) are excluded.
3. **News** (table C): the 88 scheduled 08:30 America/New_York NFP/CPI events from `news.load_events()` with ts in range.
   Event timestamps are produced from NY wall-clock via zoneinfo, so by construction they are 12:30/13:30; the test is whether
   the **market** reacts then. Per event: "5-second absolute mid move" = sum over S5 candles of |mid_c - previous mid_c| (pips)
   in [12:30, 12:33) vs [13:30, 13:33) on the same UTC date, plus the max S5 spread and total volume in the same windows. The
   DST-correct window must win. Secondary: the most active UTC minute (sum of |S5 mid change|) in [12:00, 14:00) falls within 5 min of
   the DST-correct release.
4. **Sessions** (table D): `bars.make_bars(s5, "M5")` in memory for a summer week (2013-06-03), winter week (2013-01-28) and gap
   week (2013-03-11); `run_detector(SessionFeatures("M5"), bars)`; compare `sess_in_rollover`, `sess_kz_*`, `sess_dst_gap`,
   `sess_news_min_since` against the measured M5 `spread_max` and independent NY-offset arithmetic (+4 h / +5 h, no zoneinfo).
   The Oct/Nov gap week (2013-10-28) is beyond the data and was skipped.

## A. Pooled spike minute by year x regime (spread in pips)

| year | regime | baseline med | peak med | peak-med minute | baseline p90 | peak p90 | elevated window |
|---|---|---|---|---|---|---|---|
| 2010 | mixed | 1.0 | 2.0 | 21:07 (+8 ties) | 1.8 | 10.0 | not resolved |
| 2010 | summer | 0.9 | 1.8 | none (plateau, 120 ties) | 1.3 | 10.0 @19:45 (+74 ties) | not resolved |
| 2010 | winter | 1.2 | 2.0 | 22:00 (+43 ties) | 1.6 | 10.0 @20:45 (+74 ties) | not resolved |
| 2011 | mixed | 1.4 | 5.0 | 21:40 | 2.45 | 15.0 @21:34 | n/a (n=40 per minute) |
| 2011 | summer | 1.4 | 2.0 | none (34 ties) | 1.8 | 10.0 @19:45 (+74 ties) | not resolved |
| 2011 | winter | 1.3 | 2.3 | 22:04 (+1 tie) | 1.5 | 10.0 @20:45 (+74 ties) | not resolved |
| 2012 | mixed | 1.2 | 1.8 | none | 1.4 | 10.0 | not resolved |
| 2012 | summer | 1.2 | 1.8 | none | 1.3 | 10.0 | not resolved |
| 2012 | winter | 1.2 | 1.8 | none (120 ties; 21:00 listed) | 1.4 | 10.0 | not resolved |
| 2013 | mixed | 1.7 | 3.45 | **21:00** | 2.0 | 10.0 @21:02 | 21:00-22:30 |
| 2013 | summer | 1.5 | 5.4 | **21:00** | 1.9 | 10.0 @**21:00** | 20:53-22:30 |
| 2013 | winter | 1.4 | 2.9 | **22:00** | 1.7 | 5.7 @**22:00** | 21:49-23:00 |

Reading it: 2013 is unambiguous and matches the claim exactly (summer 21:00, winter 22:00, gap 21:00-21:02). For 2010-12 the
pooled median is flat at 1.8-2.3 pips (a plateau with many tied minutes, i.e. the median does not resolve the spike, because the
spike is a few S5 candles on a minority of days). The p90 maximum of 10.0 pips at 19:45 (summer) / 20:45 (winter) for 2010-2012 is
**not** the rollover: it is a Friday-only pre-close artifact (see Anomalies). The widening is not instantaneous: in 2013 the pooled
median stays above 1.25 x baseline for about 1.5 h after the spike (summer to 22:30, winter to 23:00).

## B. Day-level A/B test: which window holds the spike (Mon-Fri, full-coverage days)

`days` = days tested; `detect` = days with a detectable spike; `ok` = points to the DST-correct window (21:00 US-DST, 22:00 not);
`wrong` = points to the other window; `tie` = equal maxima. `spike` = median max spread (pips) in the DST-correct window on
detectable days. `+-2 min` = share of correct days whose peak candle is within 2 minutes of the top of the hour.

| year | regime | days | detect | ok | wrong | tie | spike (pips) | median offset (min) | +-2 min |
|---|---|---|---|---|---|---|---|---|---|
| 2010 | summer | 84 | 6 | 6 | 0 | 0 | 3.25 | -0.5 | 0.83 |
| 2010 | winter | 66 | 7 | 2 | 0 | 5 | 10.0 | 3.5 | 0.50 |
| 2010 | mixed | 7 | 0 | 0 | 0 | 0 | - | - | - |
| 2011 | summer | 108 | 15 | 9 | 4 | 2 | 3.3 | 0 | 0.56 |
| 2011 | winter | 55 | 15 | 15 | 0 | 0 | 3.4 | -1 | 0.73 |
| 2011 | mixed | 9 | 5 | 1 | 3 | 1 | 2.7 | 0 | 1.00 |
| 2012 | summer | 39 | 1 | 1 | 0 | 0 | 3.0 | 2 | 1.00 |
| 2012 | winter | 44 | 12 | 12 | 0 | 0 | 3.85 | 0 | 0.83 |
| 2012 | mixed | 1 | 0 | 0 | 0 | 0 | - | - | - |
| 2013 | summer | 87 | 87 | 83 | 4 | 0 | 7.4 | 0 | 0.78 |
| 2013 | winter | 48 | 47 | 47 | 0 | 0 | 5.1 | 0 | 0.74 |
| 2013 | mixed | 12 | 12 | 7 | 5 | 0 | 4.8 | 0 | 0.71 |

Totals (2010-01..2013-08): winter 76 ok / 0 wrong / 5 tie of 81 detectable; summer 99 ok / 8 wrong / 2 tie of 109; gap 8 ok /
8 wrong / 1 tie of 17. Overall 183 ok / 16 wrong / 8 tie of 207. The 2010 winter ties are days where both windows hit the
same 10.0-pip value (stray wide quotes), not a DST signal.

Spike presence in the DST-correct window (max >= max(3 pips, 2 x baseline), no comparison to the other window), all Mon-Fri days:
2010 13/157, 2011 30/172, 2012 13/84, 2013 144/147 (summer 87/87, winter 47/48, gap 10/12). In 2013 the DST-**wrong** window is
quiet in winter (0/48 days have a 21:00-window spike; median max 1.7 pips vs 5.1 in the correct window) but not in summer, where a
second bump at 21:55-22:15 (median max 3.7 pips, spike present on 74/87 days) accompanies the 21:00 spike (median 7.4 pips).
Because a London-clock rollover would put a winter-style spike at 22:00 in summer and a 21:00 spike in winter, the winter
silence at 21:00 together with the summer 21:00 dominance (83/87) rejects a London-clock or fixed-UTC alternative for 2013.

Unconstrained check (argmax of the per-minute max spread over 18:00-01:00, 2013 only): summer 103/132 days peak within
[exp-10 min, exp+30 min], 8 within the other hour's window; winter 49/57 and 0; gap 8/18 and 3. The remainder are Sunday opens
and sporadic 18:00 / 00:xx events (see Anomalies).

## C. 08:30 NY news reaction timing (NFP, CPI; 2010-01..2013-08)

"win move/vol/spread" = the DST-correct 3-minute window has the larger abs S5 mid move / volume / max spread than the other
hour. "top min" = most active minute in 12:00-14:00 lies within 5 minutes after the DST-correct release. Median 3-min abs mid move
in pips.

| event | US DST | n | win move | win vol | win spread | top min (<=5 min) | median move 12:30 | median move 13:30 |
|---|---|---|---|---|---|---|---|---|
| NFP | summer (12:30) | 29 | 29 | 29 | 29 | 25 | **114.8** | 30.1 |
| NFP | winter (13:30) | 15 | 15 | 15 | 15 | 15 | 14.9 | **110.9** |
| CPI | summer (12:30) | 30 | 28 | 27 | 28 (+1 tie) | 17 | **48.2** | 20.7 |
| CPI | winter (13:30) | 14 | 13 | 13 | 13 | 7 | 17.7 | **39.5** |
| all | summer | 59 | 57 | 56 | 57 (+1 tie) | 42 | 69.5 | 25.9 |
| all | winter | 29 | 28 | 28 | 28 | 22 | 15.3 | 68.9 |

Move test 85/88 = 96.6% (summer 96.6%, winter 96.6%); volume 84/88; spread 85/88 (+1 tie). Median largest single 5-second mid move
in the window: NFP 15.4 pips at 12:30 (summer) vs 3.2 at 13:30, and 14.4 at 13:30 (winter) vs 1.7 at 12:30; the median max S5
spread in the winning window is 10.0 pips (feed cap) vs 1.1-1.2 in the other. By year (move test, US DST on/off): 2010 16/16 and 8/8, 2011 15/16 and 7/8, 2012 15/16 and 8/8,
2013 11/11 and 5/5.

Failures of the move test (all CPI, all with a bigger move in the other hour; causes not investigated):
2011-09-15 (US DST; 57.4 vs 63.3 pips; top 5-s move at 13:00:05), 2011-12-16 (winter; 42.0 vs 20.7), 2012-04-13 (US DST; 20.8
vs 31.4). The secondary "top minute" criterion is weaker (64/88; NFP 40/44, CPI 24/44) because other releases in the 12:00-14:00
window (e.g. 14:00 UTC data in summer) and post-release drift often exceed CPI's muted reaction; the 3-minute same-day A/B test is the
primary evidence. The NFP "top min" misses (2010-08-06, 2011-06-03, 2012-06-01, 2013-06-07) are post-release moves later in the
hour; in 3 of the 4 the single largest S5 candle is still at 12:30-12:49.

## D. SessionFeatures cross-check (M5 bars built in memory)

| week | `sess_in_rollover` bars (ts_close UTC) | top M5 bar by mean spread_max, Mon-Thu | in flag | `sess_dst_gap` |
|---|---|---|---|---|
| summer 2013-06-03 | 20:55 21:00 21:05 21:10 | close 21:05 (bar 21:00-21:05), 6.8 pips | yes | 0 |
| winter 2013-01-28 | 21:55 22:00 22:05 22:10 | close 22:05 (bar 22:00-22:05), 5.0 pips | yes | 0 |
| gap 2013-03-11 | 20:55 21:00 21:05 21:10 | close 22:00 (bar 21:55-22:00), 4.45 pips; second: close 21:05, 4.32 pips | second only | 1 on 1439/1439 bars |

Friday close: flagged bars are truncated to 20:55-21:00 (summer/gap) and 21:55-22:00 (winter) because FX closes at 17:00 NY.
The flag follows the NY clock (21:00 UTC in the gap week), consistent with the NY-clock expectation. Per-day top bar inside the
flag: summer Mon-Thu 4/4 (Fri 06-07 peak at 20:35, 15 pips, outside), winter 2/4 Mon-Thu (22:05 on Tue, Thu; 22:25 and 22:30 on
Mon, Wed with 4.5-6.1 pips, i.e. small-spike days), gap Mon 03-11 and Fri 03-15 inside, Tue-Thu outside (peak at the 21:30/21:55-22:00
bump).

Killzone starts (first bar whose `ts_close` is inside the window, two weekdays per week) equal NY wall-clock start + 4 h (summer, gap) /
+ 5 h (winter) on every check, no mismatches:

| killzone (NY start) | summer / gap UTC | winter UTC |
|---|---|---|
| asia 20:00 | 00:00 | 01:00 |
| london 02:00 | 06:00 | 07:00 |
| ny_am 07:00 | 11:00 | 12:00 |
| london_close 10:00 | 14:00 | 15:00 |
| ny_pm 13:30 | 17:30 | 18:30 |

(Bars are stamped at close and windows are half-open [start,end), so the first inside bar closes at the start instant, per the module's
documented convention.) The 08:30 NY release itself: `sess_news_min_since` = 0 at the bar closing 12:30 UTC (Fri NFP, summer;
also Thu 12:30 ECB press conference and Thu 11:45 ECB decision) and 13:30 UTC (Fri NFP, winter; also Wed 19:15 FOMC), so the news
feature and the measured reaction agree.

## Anomalies

1. **Friday pre-close 10-pip quotes, 2010-2012 (feed artifact, tracks the NY clock).** Day-level peaks of exactly 10.0 pips at
   19:45 UTC (summer) / 20:45 UTC (winter) = 15:45 NY, Fridays only, on 82 and 44 days (49 in 2010, 51 in 2011, 26 in 2012), with
   the p90 stuck at 10.0 for the following 75 minutes up to the Friday close. It also follows DST (same NY time), so it does not
   contradict T3, but it pollutes unconstrained argmax/p90 profiles in 2010-12. Recommend any spread-profile or blackout
   calibration (P0.6, P2.1) treat 15:45-17:00 NY Friday in 2010-12 as suspect. A related Nov-Dec 2012 Friday cluster (6 days, 5.0
   pips at 21:00 UTC = 16:00 NY) is the same class.
2. **Secondary bump at 21:50-22:00 UTC in summer/gap days.** 16 detectable days point to the 22:00 window although US DST
   is on: 2011-03-15, 03-16, 06-21, 08-01, 08-04, 10-12, 11-03; 2013-03-12, 03-13, 03-18, 03-20, 03-27, 04-25, 04-29, 05-06, 07-15.
   Peaks sit at 21:51-21:59 (e.g. 2013-03-13 7.1 pips at 21:55-21:59; 2013-04-29 14.7 pips), i.e. not a shifted rollover, an extra
   event before 22:00 on days when the 21:00 spike is also present (2013 gap days: 21:00-window max 2.5-5.2 pips). Cause not
   identified from this data.
3. **Gap weeks.** 2013 gap-period days split 7 (21:00) vs 5 (22:00) with a 21:00 spike present on 10/12; 2011 gap 1 vs 3. The
   S5 close-spread alone does not separate "NY-clock rollover plus a 22:00 bump" from a regime where OANDA's widening starts
   later. No Oct/Nov gap data exists beyond 2012 here, and 2013-10 is not yet downloaded.
4. **Sparse early feed.** 2010-12 S5 close spreads are near-constant (about 1.8 pips) with rare spike candles, so only 13-30 days
   per year show any rollover spike; the pooled median has long tie plateaus. The 2013 spike is much larger (summer 7.4 pips
   median, 15 pips cap) and present every day.
5. **Off-time single days (not DST related).** 2013 detectable days with the peak elsewhere: 2013-06-07 (NFP Friday, peak 20:34,
   15 pips), 2013-06-21 and 07-12/07-26 (Fridays, peak 20:29-20:42), 18:00 UTC window-start spikes (2010-2013, Tue-Wed), and
   Sunday market-open quotes (excluded from table B).
6. **Spike width.** The `sess_in_rollover` window (16 min, NY 16:55-17:10) covers the spike bar, not the full widening (about 1.5 h
   above 1.25 x baseline in 2013). Not a T3 failure; relevant if the flag is used as a cost/blackout proxy.

## Limits

- Covered: 2010-01 .. 2013-08 only (2013 ends in August: no 2013 Oct/Nov gap, no 2013 post-Nov winter). The statement "every
  year" is verified for 2013 summer/winter only on a measurable spike, and for 2010-12 only on the few days where a spike is visible.
  Re-run when the S5 download completes to extend to 2021 (the script auto-detects the available months and guard-checks them).
- Spread = close spread of S5 candles (a candle exists only when a tick occurred), not time-weighted. Rollover spikes shorter than
  one candle may be missed in the thin 2010-12 data.
- News reaction compares same-day 3-minute windows an hour apart; concurrent releases in the other hour (CPI days) can reverse a
  single case. No placebo against non-event days. CPI timing at 08:30 NY is the only CPI series in `news_events.csv`.
- Detection threshold (3 pips and 2 x baseline) and windows A/B were fixed before looking at per-day results of the final table.
  Day counts per cell in 2010-12 are small (1-15), so those rows are indicative only.
- Session check uses three 2013 weeks (summer, winter, gap); killzone matches were checked on two weekdays per week.
- Data root is the main checkout `/Users/arnavpalawat/code/personal/tcn-alpha/data` (the worktree has no `data/`); scripts are run
  with the main checkout as the working directory.

## Reproduction

Scratch scripts (throwaway, not in the repo) live in
`/private/tmp/claude-502/-Users-arnavpalawat-code-personal-smc-ml/7d47dff2-c5cd-472f-aca4-cd4d52312ba5/scratchpad/t3/`
(`t3_main.py` = tables A, C, D and the unconstrained day check; `ab.py` = table B, reproduced in the appendix below;
`extra.py` = presence stats and per-bar M5 check). Each reads S5 from `data/candles/oanda/EUR_USD/S5/`, calls
`splits.guard((start, end), "development", instrument="EUR_USD")` on the whole range first, and writes only to the scratch `out/`.

```
S=/private/tmp/claude-502/-Users-arnavpalawat-code-personal-smc-ml/7d47dff2-c5cd-472f-aca4-cd4d52312ba5/scratchpad/t3
mkdir -p $S/out
cd /Users/arnavpalawat/code/personal/tcn-alpha
PYTHONPATH=src python3.12 -B $S/t3_main.py $S/out   # tables A, C, D
PYTHONPATH=src python3.12 -B $S/ab.py $S/out         # table B (writes out/ab.parquet)
S=$S PYTHONPATH=src python3.12 -B $S/extra.py        # presence stats, M5 per-bar session check
```

If the scratch directory is gone, rebuild from the Method section; the appendix holds the full table-B script.

## Appendix: table B script (`ab.py`)

```python
import datetime as dt, glob, sys
from pathlib import Path
import polars as pl
from tcn_alpha.data import candles, qa, splits
pl.Config.set_tbl_rows(200); pl.Config.set_tbl_cols(30); pl.Config.set_tbl_width_chars(220)
ROOT=Path("data"); INS="EUR_USD"; UTC=dt.timezone.utc
months=sorted(Path(p).stem for p in glob.glob(str(ROOT/f"candles/oanda/{INS}/S5/*.parquet"))); months=[m for m in months if m<"2022"]
y,m=map(int,months[-1].split("-")); START=dt.date(int(months[0][:4]),int(months[0][5:]),1); END=dt.date(y+(m==12),1 if m==12 else m+1,1)
splits.guard((dt.datetime.combine(START,dt.time(),UTC),dt.datetime.combine(END,dt.time(),UTC)-dt.timedelta(microseconds=1)),"development",instrument=INS)
p=qa.prepare(candles.load(ROOT,INS,"S5",START,END),INS).filter(~pl.col("off_session")).with_columns(pl.col("ts").dt.date().alias("d"),pl.col("ts").dt.weekday().alias("wd"))
def mx(a,b): return p.filter((pl.col("utc_minute")>=a)&(pl.col("utc_minute")<b)).group_by("d").agg(pl.col("spread_pips").max().alias("mx"),pl.col("spread_pips").arg_max().alias("i"),pl.col("ts").sort_by("spread_pips",descending=True).first().alias("tpk"),pl.col("regime").first(),pl.col("year").first(),pl.col("wd").first(),pl.col("us_dst").first())
A=mx(20*60+55,21*60+15).rename({"mx":"mxA","tpk":"tA"}); B=mx(21*60+55,22*60+15).rename({"mx":"mxB","tpk":"tB"}).select("d","mxB","tB")
base=p.filter((pl.col("utc_minute")>=18*60)|(pl.col("utc_minute")<60)).group_by("d").agg(pl.col("spread_pips").median().alias("base"),pl.len().alias("n"))
D=A.join(B,on="d").join(base,on="d").filter((pl.col("wd")<=5)&(pl.col("n")>2000))  # Mon-Fri UTC dates, full coverage
D=D.with_columns(pl.max_horizontal("mxA","mxB").alias("top")).with_columns((pl.col("top")>=pl.max_horizontal(pl.lit(3.0),pl.col("base")*2)).alias("det"))
D=D.with_columns(pl.when(pl.col("mxA")>pl.col("mxB")).then(pl.lit("21")).when(pl.col("mxB")>pl.col("mxA")).then(pl.lit("22")).otherwise(pl.lit("tie")).alias("pt"),
                 pl.when(pl.col("us_dst")).then(pl.lit("21")).otherwise(pl.lit("22")).alias("exp"))
D=D.with_columns((pl.col("pt")==pl.col("exp")).alias("ok"),(pl.col("pt")!=pl.col("exp")).alias("bad"))
Dd=D.filter(pl.col("det"))
T=(Dd.group_by("year","regime").agg(pl.len().alias("n_det"),pl.col("ok").sum().alias("ok"),(pl.col("pt")=="tie").sum().alias("tie"),((pl.col("pt")!="tie")&pl.col("bad")).sum().alias("wrong"),
   pl.when(pl.col("exp")=="21").then(pl.col("mxA")).otherwise(pl.col("mxB")).median().alias("med_spike_pips")).sort("year","regime"))
tot=D.group_by("year","regime").agg(pl.len().alias("days"),pl.col("det").sum().alias("detect")).sort("year","regime")
T=tot.join(T.drop("n_det"),on=["year","regime"],how="left").fill_null(0).sort("year","regime"); print(T)
print("TOTAL",Dd.height,"ok",Dd["ok"].sum(),"wrong",Dd.filter((pl.col("pt")!="tie")&pl.col("bad")).height,"tie",Dd.filter(pl.col("pt")=="tie").height)
Dd2=Dd.with_columns(((pl.when(pl.col("exp")=="21").then(pl.col("tA")).otherwise(pl.col("tB"))).dt.hour().cast(pl.Int32)*60+(pl.when(pl.col("exp")=="21").then(pl.col("tA")).otherwise(pl.col("tB"))).dt.minute().cast(pl.Int32)).alias("pkmin"))
Dd2=Dd2.with_columns(pl.when(pl.col("exp")=="21").then(pl.col("pkmin")-21*60).otherwise(pl.col("pkmin")-22*60).alias("off"))
print(Dd2.filter(pl.col("ok")).group_by("year","regime").agg(pl.col("off").median().alias("med_off_min"),pl.col("off").quantile(.1).alias("p10"),pl.col("off").quantile(.9).alias("p90"),(pl.col("off").abs()<=2).mean().round(2).alias("frac_within2min")).sort("year","regime"))
print("WRONG days:"); print(Dd.filter((pl.col("pt")!="tie")&pl.col("bad")).select("d","wd","regime","us_dst","mxA","mxB","base","pt","exp").sort("d"))
print("GAP-regime (mixed) detail 2013:"); print(D.filter((pl.col("regime")=="mixed")).select("d","wd","mxA","mxB","base","det","pt","exp").sort("d").filter(pl.col("d")>=dt.date(2010,1,1)).tail(16))
# fixed-quote check: fraction of days per year with S5 spread constant in rollover window
D.write_parquet(sys.argv[1]+"/ab.parquet"); T.write_csv(sys.argv[1]+"/ab_T.csv")
# per-5min detail for 2013 gap days
for dd in [dt.date(2013,3,13),dt.date(2013,3,14)]:
    q=p.filter((pl.col("d")==dd)&(pl.col("utc_minute")>=20*60+45)&(pl.col("utc_minute")<22*60+30)).group_by(pl.col("ts").dt.truncate("5m").alias("b")).agg(pl.col("spread_pips").max().alias("mx"),pl.col("spread_pips").median().alias("md")).sort("b")
    print(dd); print(q.filter(pl.col("mx")>=3.5))

print("MEDIANS of window maxima (pips) on detectable days, by year x regime: mxA(21:00 win), mxB(22:00 win), base")
print(Dd.group_by("year","regime").agg(pl.col("mxA").median(),pl.col("mxB").median(),pl.col("base").median(),pl.len()).sort("year","regime"))
print("ALL days (not only detectable) 2013:")
print(D.filter(pl.col("year")==2013).group_by("regime").agg(pl.col("mxA").median(),pl.col("mxB").median(),pl.col("base").median(),pl.len()).sort("regime"))
```
