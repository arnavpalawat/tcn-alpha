# SMC detector spec (v0, draft)

> **Status:** v0.2, 2026-12-17 (v0.1: data source switched to OANDA S5 bid/ask candles; v0.2: user decisions D1–D8 settled). This is the build spec `docs/PLAN.md` asks for: causal, parameterized
> rules for every SMC detector, label and concept neuron. It is distilled from `research/smc/` (ranking
> in `research/smc/README.md`, evidence and sources in files 01–06). **All user decisions D1–D8 and Q2 are
> settled (§9; brain decisions, 2026-12-17).** Numeric parameters still marked "proposed" are
> defaults to be tuned on the development window and logged as trials. Change this file when a decision lands and
> announce it in the brain, because detectors, labels and neurons all depend on it.

## 0. Read this first

1. **No SMC concept has proven edge on EURUSD.** Every controlled test found nothing over matched random
   zones/entries (research/smc/06). Build the detectors as **context and structure**, and prove any
   edge with placebo baselines on our own data (§7). The best-evidenced ingredients are time-of-day/session
   and round-number order clustering. They are about volatility, cost and where moves accelerate, not direction.
2. **Causality is the whole game.** Every event has a `known_at` bar. Nothing may be stamped earlier.
   The `smartmoneyconcepts` package violates this (centered swing windows, back-dated BOS/CHoCH/OB,
   future-scanned sweep and mitigation columns, a whole-dataset liquidity tolerance). **Do not use it for
   labels.** It may serve as a spec oracle only after shifting its outputs to their confirmation bars.
3. **One code path.** The same detector code runs in backtest, training and live (PLAN invariant).
   Detectors are incremental (bar-by-bar state machines), never whole-series passes.

## 1. Global conventions

| Item | Rule |
|---|---|
| Time key | Store raw UTC timestamps. Derive all session features with a tz database (`zoneinfo`): `America/New_York` for ICT windows, `Europe/London` for London-clock features. **Never fixed UTC offsets.** |
| FX day | 17:00 NY → 17:00 NY (rollover; 21:00 UTC in US summer, 22:00 UTC in winter). Week: Sun 17:00 NY → Fri 17:00 NY. (d-dc39) |
| Source data | OANDA v20 **S5 bid/ask candles** (EURUSD 2010→; GBPUSD/USDJPY for concept pretraining only, decision d-84a9). S5 is the finest resolution we have: anything this spec calls "tick-level" means S5. Dukascopy/HistData are QA cross-checks only. |
| Bars | Built from S5 by `src/tcn_alpha/data/bars.py`: M1, M5, M15, H1, H4, D, W, labeled by **close** time (`ts_close`, UTC). M1–H1 are UTC buckets; H4/D/W follow the NY clock and the 17:00 NY FX day. `mid_h`/`mid_l` are approximations (max/min of per-S5 (bid+ask)/2). Gaps are never filled. |
| Price series | Geometry (swings, FVG, OB, structure) uses **mid**. Level breaches, sweeps and fills are tested on the **executable side**: BSL / buy fills on the **ask**, SSL / sell fills on the **bid**. Spread is a first-class column. (d-e3d1) |
| Volatility unit | `ATR(14)` on the same timeframe. When ATR qualifies a bar's *own* event (displacement, sweep depth), use `ATR[t-1]`. Express all distances and sizes in ATR units, plus pips where cost matters. |
| Break test | Close-based (`close` beyond the level) is the default for BOS/CHoCH and invalidation. Wick-based variants are separate columns. Touched/mitigated count on a wick (d-0702). |
| HTF join | An LTF row at time t may only see HTF bars whose close time is ≤ t (the last **completed** bar). Never join the forming bar. |
| Parameters | Chosen on the development window only, then frozen. Every variant tried is logged as a trial (feeds DSR/PBO). |

### Event record (shared shape for every detector output)
```
event_id, type, direction(+1/-1), tf, known_at (bar close ts, UTC),
anchor_at (bar the event refers to, e.g. the pivot bar; info only, NEVER used as a feature time),
price / top / bottom, attrs{...}, state{...}  (mutable state is updated only with bars ≤ now)
```
Rule: **features and labels are joined on `known_at`, never on `anchor_at`.**

## 2. Concept roles at a glance

Tier comes from research/smc/README.md. Role is how the concept enters the system.

| Concept | Tier | Role |
|---|---|---|
| Killzone / session window | S | Input (deterministic) |
| Session opens (London, NY) | S | Input |
| PDH/PDL, PWH/PWL, PMH/PML | S | Input + liquidity registry |
| Round numbers (00/50 + stop zone) | S | Input (+ placebo grid) |
| High-impact news | S | Input + blackout filter |
| Swing pivots | A | Input (multi-scale), feeds everything |
| Structure state (entry TF, HTF) | A | **Neuron** |
| BOS | A | **Neuron** |
| HTF bias alignment | A | **Neuron** or input |
| Displacement | A | **Neuron** (continuous + binary) |
| Asian range (+ sweep) | A | Input + registry |
| Rollover spread window | A | Input + blackout filter |
| FVG presence/size, fill state | A | **Neuron** (presence/size), input (fill state) |
| BSL/SSL, session H/L, unswept registry | A | Input (registry summaries) |
| Mitigation / zone invalidation | A | Input (state bookkeeping) |
| Internal vs external structure | A | Two swing scales, not a separate concept |
| Midnight / 8:30 open, 4pm fix | A | Input |
| CHoCH | B | **Neuron** (low base rate) |
| Sweep vs breakout | B | **Neuron** (delayed-confirmation label) |
| Order block | B | **Neuron** (impulse-origin zone) + setup stage |
| Premium/discount | B | Input, continuous `pd_pos` |
| EQH/EQL | B | Input via registry (one fixed tolerance) |
| Composite setups (sweep→CHoCH→OB/FVG, CRT, Silver Bullet, 2022 model, unicorn, AMD) | B–C | Setup generator stages and **evaluation slices**, never neurons |
| OTE 62–79%, breaker, IFVG, BPR, inducement, MSS, Judas, PD-array matrix, other blocks, weekly profiles, macros | C | Do not build. Derive later only if an ablation shows gain. |

> **Resolved (d-309d):** breakers and OTE bins are dropped from scope; OB and continuous `pd_pos` +
> retracement depth are kept. This supersedes PLAN §1's breaker/OTE scope.

## 3. Dependency order

```
OANDA S5 bid/ask ─► bid/ask/mid bars + spread ─► ATR
  ├─► time features (killzones, opens, news, rollover)            [no price dependency]
  ├─► level registry: PDH/PDL…, session H/L, round numbers         [completed periods only]
  ├─► FVG (3-bar) ─► FVG fill state
  ├─► displacement
  └─► swing pivots (n_int, n_ext; HTF from completed HTF bars)
         ├─► structure state ─► BOS / CHoCH (+ displacement qualifier)
         │                         └─► order block (needs break) ─► mitigation state
         ├─► EQH/EQL ─► registry
         ├─► dealing range ─► pd_pos
         └─► HTF alignment
  registry + bars ─► sweep / breakout events
  all of the above ─► setup generator ─► triple-barrier labels
```

## 4. Detector specs

### D1. Swing pivots
```
at close of bar t, candidate c = t - n
swing_high(t): high[c] >  max(high[c-n .. c-1]) and high[c] >= max(high[c+1 .. t])
swing_low(t):  low[c]  <  min(low[c-n .. c-1])  and low[c]  <= min(low[c+1 .. t])
known_at = t ; anchor_at = c ; price = high[c] / low[c]
```
- Params: `n_int=3` (internal) and `n_ext=15` (external) on M5, scale set per TF (d-442d). Tie rule: strict on the left, non-strict on the right (fixed above).
- Lag: exactly n bars. Alternation cleanup (two same-type pivots in a row) must be incremental and emitted as an event, never retroactive.
- Optional ATR-magnitude zigzag variant (tier B): a state machine that confirms when price retraces `k·ATR` from the running extreme. Never use a library zigzag over the whole array.

### D2. Structure state
- `state ∈ {bull, bear, range}`, updated only on swing-confirmation or break events.
- Convention A (swing sequence): bull if the last two confirmed highs and lows both ascend, bear if both descend, otherwise carry the previous state.
- Convention B (break-driven): flipped by CHoCH (D3). **Decided: B for the neuron label (CHoCH flips state immediately, d-442d); A logged as an attribute.**
- Computed per scale (int/ext) and per TF (entry TF, H1, H4).

### D3. BOS / CHoCH
```
protected_low  = the swing low that produced the latest swing high (bull state)
protected_high = the swing high that produced the latest swing low (bear state)
BOS_bull(t)   : state==bull and close[t] > last unbroken confirmed swing high
BOS_bear(t)   : mirror
CHoCH_bear(t) : state==bull and close[t] < protected_low   -> state := bear
CHoCH_bull(t) : mirror
known_at = t (break bar close); each swing level can be broken once
attrs: level, swing anchor_at, break_margin_atr, displacement_score (D4) at t
```
- Decided (d-442d): BOS breaks the last unbroken confirmed swing; CHoCH breaks the protected swing; the state flips immediately.
- A wick through a level that closes back inside is a **sweep** (D7), not a BOS.

### D4. Displacement
```
body[t] = |close-open| ; rng[t] = high-low
disp(t) : body[t] >= m * ATR[t-1]  and  body[t]/rng[t] >= r
disp_score(t) = body[t] / ATR[t-1]          (continuous neuron target)
disp_move(t)  : same-direction bodies over last j bars sum >= M * ATR[t-1]  OR an FVG formed in last j bars
```
- Proposed: `m=1.5`, `r=0.6`, `j=3`. Use the mid series, and flag bars whose spread exceeds its rolling 90th percentile (fake bodies at rollover/news).
- Session opens and news produce displacement with no structural meaning, so keep time features visible to the head.

### D5. HTF alignment
`htf_state(t)` = D2 computed on completed H1/H4 bars only. `aligned(t) = sign(ltf_event) == sign(htf_state(t))`.
Lag is one HTF bar plus `n_htf` HTF pivot bars. This is the most common place a leak gets in (§6, test T2).

### D6. Liquidity level registry
An append-only registry. Each level carries `type, side (BSL above / SSL below), price, created_at (known_at), swept_at (null until breached), swept_kind, age`.

| Type | Rule | created_at |
|---|---|---|
| PDH/PDL, PWH/PWL, PMH/PML | High/low of the last **completed** day/week/month (FX day, §1) | Period close |
| Session H/L | Asia 20:00–00:00 NY (d-c493), London 02:00–05:00 NY, NY AM 07:00–10:00 NY. Running extremes are a separate `*_running` column | Session close |
| Round numbers | Grid `k·0.0050`. `is_00` when k is even. Stop zone = 5–10 pips beyond | Static |
| Placebo grid | Same machinery at 17-pip spacing with an offset, for ablation only | Static |
| Swing levels | Confirmed D1 pivots | Pivot `known_at` |
| EQH/EQL | A new confirmed pivot joins an unswept group if `|p−level| ≤ c·ATR`, with ≥2 members ≥ s bars apart. Level = outermost member | Second member's `known_at` |

- EQH/EQL proposed `c=0.15`, `s=5`. Groups only grow forward; history is never regrouped.
- Per-bar features: signed distance (ATR units and pips) to the nearest unswept BSL and SSL by type, count within 1 ATR, age, distance to the nearest 00 and 50 level, and `crossed_round_within_m_bars`.

### D7. Sweep vs breakout (delayed-confirmation label)
Given level L (BSL case; SSL mirrors on the bid), with breach at bar t: `ask_high[t] > L + eps`, where `eps = max(0.1·ATR[t-1], spread_t + 0.2 pip)`.
```
wick_sweep        : close[t] <= L                                   known_at = t
failed_breakout   : close[t] > L and close[t+j] < L for some j<=N   known_at = t+j
held_breakout     : close[t] > L and no close back inside within N  known_at = t+N
attrs: penetration_atr, bars_beyond, time_beyond (from S5 candles, 5 s resolution), level type
```
- `N=3` entry-TF bars (d-87cd): the resolved class is a delayed training target only, never a live input.
- The live neuron must predict the outcome **at bar t** from information up to t. The resolved class is a *delayed target*, never an input.
- One sweep neuron stands in for spring/upthrust, CRT candle 2, Turtle Soup and the 2022-model sweep stage.

### D8. Fair value gap + fill state
```
at close of t (candle 3):
 bull FVG: low[t]  > high[t-2]   zone=[high[t-2], low[t]]
 bear FVG: high[t] < low[t-2]    zone=[high[t], low[t-2]]
 known_at = t (NOT the middle candle t-1)
keep if height >= k*ATR[t]  and  height >= q*median_spread(tod)
fill state (running, bars > known_at only):
 penetration = clipped fraction of the zone traded back into (executable side)
 touched / half (CE) / full / invalidated (close through far edge)
```
- Proposed `k=0.25` and `q=3` (on M1/M5 most raw FVGs are smaller than the spread). Consecutive gaps are merged only incrementally.
- Tag each gap with its TF, and detect when an M5 gap sits inside an H1 gap so the same event is not counted twice.

### D9. Order block + mitigation
Definition (structure-break-linked, d-9892):
```
at bar c where BOS/CHoCH fires (D3):
 bull OB = last down-close candle in (swing_anchor, c-1]  (bear mirrors)
 zone = full range of that candle (body-only as an attr)
 known_at = c   (placed in the past, knowable only at the break)
 attrs: disp_score of the impulse, fvg_left (any D8 gap in (ob, c]), liquidity_taken (OB low swept a registry level)
mitigation state (running): touched (wick, d-0702) / mitigated_close / invalidated (close beyond far edge)
```
- Keep `disp`, `fvg_left` and `liquidity_taken` as separate attributes, not a baked-in "valid OB" flag. They are collinear, and stacking them made results worse in the one test.
- FX tick volume (OANDA S5 `volume`) counts quote updates, so do not use volumetric OB variants.

### D10. Dealing range and premium/discount
`range = [last confirmed swing low, last confirmed swing high]` at the external scale. `pd_pos = (close − L)/(H − L)`. Also emit `retracement_depth` of the current leg. Continuous only: **no OTE/premium/discount bins**.

### D11. Time and session features
| Window (NY time) | UTC winter | UTC summer |
|---|---|---|
| Asian KZ 20:00–00:00 | 01:00–05:00 | 00:00–04:00 |
| London KZ 02:00–05:00 | 07:00–10:00 | 06:00–09:00 |
| NY AM KZ 07:00–10:00 | 12:00–15:00 | 11:00–14:00 |
| London close KZ 10:00–12:00 | 15:00–17:00 | 14:00–16:00 |
| NY PM KZ 13:30–16:00 | 18:30–21:00 | 17:30–20:00 |
| 8:30 data / midnight open / 17:00 roll | 13:30 / 05:00 / 22:00 | 12:30 / 04:00 / 21:00 |

(The UTC columns are arithmetic. Compute them with tz conversion, not from this table.) Sources disagree by 30–90 minutes on window edges, so the user froze the table above (d-c493): Asia 20:00–00:00, London 02:00–05:00, NY AM 07:00–10:00, London close 10:00–12:00, NY PM 13:30–16:00 NY.
- Features: sin/cos of minute-of-day in **both** NY time and UTC, day of week, killzone one-hot, minutes since and until the next boundary, a US/EU DST-gap-week flag, midnight-open and 8:30-open distances, a 4pm London fix window flag with a month-end flag.
- News: a point-in-time calendar. `time_to_next_event`, `time_since_event`, `in_blackout` (tiered windows calibrated from our own S5 spreads). Surprise values are excluded.
- Rollover: `in_rollover` (around 17:00 NY), a hard blackout for entries.

## 5. Setup generator (PLAN meta-labeling candidates)

The canonical SMC long (short mirrors), each stage time-stamped at its own `known_at`:
```
S0 htf_state==bull (D5)  ->  S1 SSL sweep (D7, wick or failed breakout)
 -> S2 CHoCH_bull or BOS_bull with disp (D3, D4) within W1 bars of S1
 -> S3 zone formed: OB (D9) and/or FVG (D8) from the S2 impulse
 -> S4 price returns into the zone within W2 bars, inside an allowed killzone, not in a blackout
 => candidate at S4.known_at ; SL beyond the S1 sweep extreme / zone far edge ; TP at the nearest opposing unswept registry level (D6)
```
- Proposed `W1=12` and `W2=24` entry-TF bars (to be tuned on the dev window and logged as trials).
- Named composites (CRT, Silver Bullet, 2022 model, unicorn, AMD) are logged as **boolean slices** on each candidate, for evaluation and not as features.

## 6. Mandatory tests (phase 1 gate)

| ID | Test |
|---|---|
| T1 | **Truncation equivalence:** for random t, a detector run on data[:t] gives output at t identical to the full-history run. Every detector, every TF. |
| T2 | **HTF join:** perturb a forming HTF bar's high/low/close. No LTF feature at an earlier time may change. |
| T3 | **DST:** the measured 17:00-NY spread spike falls at 21:00 UTC in summer and 22:00 UTC in winter, every year. The 08:30 NY release lands at 12:30 / 13:30 UTC. |
| T4 | **known_at ≥ anchor_at** for every event, and the feature join uses known_at only. |
| T5 | **Registry append-only:** no level's `created_at` or membership changes after emission. |
| T6 | **Hand-checked fixtures:** small synthetic OHLC series per detector with expected events (FVG, sweep, BOS vs wick-sweep, CHoCH flip). |
| T7 | **Spec oracle (optional):** compare to `smartmoneyconcepts` after shifting its outputs to their confirmation bars, and explain the differences rather than matching them. |

## 7. Evaluation protocol (what counts as signal)

- **Placebo first.** Every concept or setup is compared to matched placebos: random zones of the same height, direction and distance; random entries with identical exits; and the 17-pip placebo grid for round numbers. A raw "% filled" or "% respected" means nothing alone (random levels score 47–52%, and touch-within-30-days is about 95% for anything).
- **Outcome labels are separate from geometry.** Each target states its horizon, barriers, the rule for ties within a bar (resolve with S5 candles; if both barriers fall inside one S5 candle, count it as the stop being hit first), and the censoring rule.
- **Costs on the executable side.** Measure the EURUSD spread by UTC minute of day from the OANDA S5 bid/ask (median, p90, p99, per DST regime) and add a slippage model. OANDA is also the live venue, so these are the costs we would actually pay; they are wider than ECN spreads (PLAN tension 1). Break-even win rate at 1:1 is `0.5 + c/(2s)`: with c=0.6 pip and a 5-pip stop, that is 56%.
- **Overfitting:** purged and embargoed walk-forward, a trial log from day one, deflated Sharpe, PBO (CSCV), SPA against random-entry and always-flat baselines, and one sealed holdout.

## 8. Concept-bottleneck guidance

- **Neurons:** structure state (entry TF, HTF), BOS, CHoCH, displacement (score and flag), sweep outcome, FVG presence/size, OB/impulse origin, HTF alignment. Optional hard-wired kernel for the 3-bar FVG (PLAN §4).
- **Explicit context inputs to the head:** time features (D11), spread, ATR percentile, registry distances (D6), `pd_pos`. The SMC concept set is *incomplete*. Without these, missing information leaks through soft concept activations (documented CBM failure).
- **Training:** train the concept encoder independently or sequentially before the joint stage. Use hard or bounded concept outputs. Report the soft-vs-hard accuracy gap as a leakage diagnostic. Compare against an unconstrained net of the same size as an upper bound.
- **Class imbalance:** most bars have no active concept. Use class weights or "event within k bars" soft labels for rare events (CHoCH, sweep).
- **Redundancy:** FVG, displacement and BOS co-fire. Check the concept correlation matrix, and group or penalize so they do not become three neurons for one thing.

## 9. Decisions (settled by the user, 2026-12-17)

All accepted as proposed. Brain ids: D1 d-9892 · D2 d-0702 · D3 d-e3d1 · D4 d-442d · D5 d-dc39 ·
D6 d-87cd · D7 d-c493 · D8 d-309d · Q2 split d-cd2c (dev 2010–2021, validation 2022–2023, sealed
2024–2026, opened once after Gate 4).

| ID | Decision | Decided | Affects |
|---|---|---|---|
| D1 | Order block definition | Structure-break-linked (D9) | D9, S3 |
| D2 | Wick vs close for breaks and mitigation | Close for BOS/CHoCH/invalidation; wick for "touched" | D3, D8, D9 |
| D3 | Detection prices | Mid for geometry; bid/ask by side for breaches and fills | All |
| D4 | Relevant swing for BOS/CHoCH; when CHoCH flips state; internal/external scales | Protected swing; immediate flip; n=3 / n=15 on M5 | D1–D3 |
| D5 | Day boundary and timezone | 17:00 NY rollover | D6, bars |
| D6 | Sweep labels confirmed with lag N? | Yes, N=3, as a delayed target only | D7, S1 |
| D7 | Killzone table and Asian range window | ICT NY table above; Asia 20:00–00:00 NY | D6, D11 |
| D8 | Keep breakers / OTE (PLAN lists them; research says C tier)? | Drop breakers; continuous `pd_pos` instead of OTE | §2 |

## 10. First experiments (cheap, decisive; run before building the net)

1. **Linear head on the causal concept features vs placebo features** → forward returns and triple-barrier outcomes. If concepts carry no more signal than placebo, the bottleneck will starve.
2. **Round-number replication** (Osler) on EURUSD S5 data: speed and size of the move 5–10 pips beyond 00/50 vs the placebo grid.
3. **Spread profile** by minute of day and DST regime (also validates T3).
4. **Sweep outcome base rates** by level type, session and penetration depth, net of spread.
5. **FVG/OB vs matched random zones** on our data (replicates the Forex Tester and algolego designs).
6. **Displacement continuation** net of bid/ask at M1–M15.
