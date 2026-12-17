# 06 - Evidence base and ML prior art for SMC/ICT

Scope: overall evidence, not per-concept scores. Project context is in `RUBRIC.md` (EURUSD intraday/scalping, Dukascopy ticks, concept-bottleneck network, live trading).

Conventions: **[Established]** is a finding stated by a source I opened. **[Inference]** is my reasoning. **[Unverified]** means I only saw it in a search snippet or I could not read the source. Only URLs I actually fetched are linked as sources. A few pages returned unreadable PDF binary; I extracted them locally with `pdftotext` and read the text.

---

## 1. Direct tests of SMC/ICT concepts

### Headline
**[Established, with caveats]** I found **no peer-reviewed paper that tests FVGs, order blocks, liquidity sweeps or BOS/CHoCH as predictors on FX**. The searches also turned up no arXiv preprint. The direct evidence is one journal paper on gold, one vendor study, one placebo script, and practitioner posts. The absence is a finding for this project: the SMC evidence base is thin, and every claim of edge is unreplicated.

### 1a. Informatica (2026), "structure-aware" SMC/ICT pipeline for XAUUSD
Hassan et al., *Informatica* 50 (2026) 167-180. Source: https://www.informatica.si/index.php/informatica/article/view/12899/6712 (PDF, read via local text extraction).
- **[Established] Method:** hourly XAUUSD OHLC. Deterministic, "leakage-safe" primitives (sweeps, BOS/CHoCH, FVG, OB) become candidate setups. Supervised classifiers estimate whether each setup resolves favorably within a fixed horizon. Isotonic calibration on rolling folds follows, then a linear program sizes positions under proportional costs and a CVaR constraint.
- **[Established] Results:** development period Jan 2023 to May 2025, hybrid system net return 46.7%, Sharpe 1.18, MDD 6.8%. Rules-only SMC/ICT: 38.6%, Sharpe 0.86. ML-only: 34.1%, Sharpe 0.79. Held-out window Jun to Dec 2025: Brier 0.186, ECE 6.1%.
- **[Established] Telling detail:** the paper itself says predictive accuracy is "moderate". Win rates are 49.3% to 52.5%. The held-out window reports **calibration and tail risk only, not net return or Sharpe**, and the authors state absolute performance is not optimized there.
- **Weaknesses [Inference from what I read]:**
  - One instrument (gold, not EURUSD) and one timeframe (H1).
  - The development period is about 2.4 years and includes gold's 2024-25 trend. A +38.6% rules-only SMC result in a trending gold regime may be beta.
  - The cost model is a proportional spread-plus-commission proxy, not tick-level.
  - Sharpe is computed on hourly equity returns.
  - The number of design variants tried (classifiers, calibrators, LP variants, session filters) is not corrected for, so no deflated Sharpe or PBO is reported.
  - The held-out window yields no return number, which is a conspicuous omission.
  - Overall: the paper shows SMC primitives can be coded causally and fed to a calibrated classifier. It does not show an edge.
- **Use for us:** the "leakage-safe" rule is a useful design reference. For example, a break detected at time t may only use information up to t.

### 1b. Forex Tester FVG study (vendor, with a control)
Source: https://forextester.com/blog/fair-value-gap-backtest/ (author Andy Beren; the company sells backtesting software).
- **[Established, vendor-reported]** 3,703 EURUSD H1 FVGs plus a second study of 260,838 gaps across five instruments and M5/H1/H4, described by the author as pre-registered. Each gap is paired with a matched control level (same moment, direction, size and distance from price) placed at the third candle's close rather than the gap edge.
- **[Established, vendor-reported]** 94.9% of EURUSD H1 gaps filled within a month, but the control level was touched 86.4% of the time against 81.9% for the gap itself. Rejection from the gap edge was 60.7% against 58.6% for the control. A limit order at the gap edge at 1:2 R:R had a win-rate band of 24.6% to 30.9% against a 33.3% break-even, gross of spread. Stacking a sweep, an order block, a break of structure and an FVG made results worse on every timeframe tested. The author concludes the gap shows no edge beyond an arbitrary control.
- **Weakness:** commercial source, not peer-reviewed, I cannot audit the code. It is nonetheless the most methodologically sensible test I found because it uses a matched control and bounds unresolved trades.

### 1c. TradingView "FVG Statistics with Placebo Control"
Source: https://www.tradingview.com/script/Kbq3WncE-Fair-Value-Gap-FVG-Statistics-with-Placebo-Control/ (open-source indicator page, anonymous author).
- **[Established, self-reported]** Real FVG zones are paired with placebo zones of the same height, direction and distance from price on bars with no FVG. Across crypto, currencies and index futures, on M5, M30 and H1, none of 14 measurements reached significance. The pooled real-minus-placebo difference was -0.04 percentage points (95% interval about -1.2 to +1.1).
- **Weakness:** self-published, result tables not rendered in the text I could read, per-market counts not reported.

### 1d. Practitioner and hobbyist ML
**[Unverified, snippets only]** TradingView scripts (online logistic regression on 7 SMC features, tabular Q-learning), an MQL5 article (XGBoost filter on XAUUSD H1 SMC setups exported to ONNX), and a dev.to post claiming profit factors of 1.09 to 1.61 with forward results 15-25% worse than backtests after about 50 iterations on the same data. None report verifiable out-of-sample results. Treat them as design inspiration only.

### 1e. Cross-cutting weaknesses in the SMC literature
- **Look-ahead is built into the definitions** ("the last opposite candle before a move that breaks structure" is only knowable after the break). See section 4 for a concrete code-level example.
- **No multiple-testing control.** The number of setup variants (OB definitions, FVG sizes, sessions, confluence stacks) is large and untracked.
- **Costs are absent or proxied.**
- **The only controlled studies (1b, 1c) are null.** They use matched or placebo controls, which is the right test.

### 1f. What this means for the project
**[Inference]** The prior for any single SMC concept having standalone edge on EURUSD after costs should be low. A fair expectation is that the concepts function as a compact, interpretable *state description* of price structure (distance to swing levels, recency of displacement, gap presence). Any edge would have to come from the ML head or from execution and regime filters, not from the labels. Every concept should be tested against a matched placebo, as in 1b and 1c, before it gets a bottleneck neuron.

---

## 2. Technical analysis in FX, decay, and data-snooping corrections

### 2a. Profitability and decay
- **Menkhoff and Taylor (2007), "The Obstinate Passion of Foreign Exchange Professionals: Technical Analysis", *JEL* 45(4).** Source: https://ideas.repec.org/p/wrk/warwec/769.html (abstract page). **[Established]** Two stylised facts: technical analysis is widely used in FX, and certain rules applied over long periods may generate significant excess returns. Of four candidate explanations (not-fully-rational behavior, exploiting central-bank intervention, efficient information processing, capturing non-fundamental influences), the paper says all may matter somewhat, but neither irrationality nor intervention appears widespread and persistent enough to fully explain it. The abstract does not cover intraday horizons or SMC-style patterns. [Unverified: I did not read the body of the full paper, only the abstract page.]
- **Neely, Weller and Ulrich (2009), JFQA 44(2).** Read via the St. Louis Fed working paper 2006-046B: https://fraser.stlouisfed.org/docs/publications/frbsl_wp/2006-046.pdf (local text extraction). **[Established]** Using out-of-sample tests on previously studied rules, they report that 1970s and 1980s profits were genuine, not data mining, but disappeared by the early 1990s for filter and moving-average rules. Figures from the text: a portfolio of rules went from net excess return 5.11% to 2.92% between the original and ex-post samples, with average Sharpe 0.84 falling to 0.41. For the uniform portfolio rules the mean net return fell by almost 7 percentage points (to -0.11% annually, Sharpe 0.90 to -0.02), and the difference is statistically significant. The authors interpret this as consistent with Lo's Adaptive Markets Hypothesis, not with strict efficiency.
- **Hsu, Taylor and Wang (2016), "Technical trading: Is it still beating the foreign exchange market?", *JIE* 102.** **[Unverified, search snippet only]** A summary says they use 45 years of daily data on 30 currencies with data-snooping-robust stepwise tests (White 2000, Romano-Wolf 2005, Hansen 2005) and find some predictability linked to temporary non-rational behavior and market immaturity. I did not open the paper.

**[Inference]** All of this evidence is on **daily** data and classic rules (moving averages, filters, channel breakouts). None of it is evidence for M1/M5 SMC concepts. The direction of the evidence (profits decay as rules become public and costs of arbitrage fall) is, if anything, a warning for ICT-style patterns, which have been widely published and taught since about 2016. I could not find any study of decay for SMC specifically.

### 2b. Data-snooping and overfitting corrections
Descriptions below come from search results only; I did not open the original papers. **[Unverified for exact formulas]**
- **White (2000), "A Reality Check for Data Snooping", *Econometrica* 68(5).** Tests whether the best of many candidate rules beats a benchmark after accounting for the search. Bootstrap-based.
- **Hansen (2005), "A Test for Superior Predictive Ability", *JBES*.** Studentizes and re-centers the null so that poor and irrelevant alternatives do not dilute power. Preferred over the original Reality Check in most applications.
- **Bailey and López de Prado (2014), "The Deflated Sharpe Ratio", *JPM* 40(5).** Deflates an observed Sharpe by the number of trials, plus skewness and kurtosis. Needs an honest count of every variant tried.
- **Bailey, Borwein, López de Prado and Zhu (2017), "The Probability of Backtest Overfitting", *J. Comput. Finance* 20(4).** CSCV estimates PBO: the probability that the in-sample best configuration ranks below median out of sample.

**What this implies for the project [Inference]:** log every detector parameterization and model variant as a "trial". Report DSR and PBO on the final selection, run SPA/Reality Check against a naive benchmark (always-flat and a random-entry placebo with the same exit rules), and keep a final holdout untouched by any parameter choice.

---

## 3. Microstructure basis for SMC: real versus myth

### 3a. What is supported
- **Order clustering at round numbers is documented.** Osler (2003), "Currency Orders and Exchange Rate Dynamics: Explaining the Success of Technical Analysis", *Journal of Finance* 58(5). Source read: NY Fed Staff Report 125 text, https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr125.pdf (local text extraction). **[Established]** The data are 9,667 stop-loss and take-profit orders at a large dealing bank (Sept 1999 to Apr 2000; 43% dollar-yen, 33% euro-dollar, 24% dollar-pound). Requested execution rates cluster strongly at round numbers (about 8.7% of orders at levels ending in 00). Take-profit orders cluster more at round numbers than stop-losses (9.3% vs 4.4% at exactly "00"). Stop-loss buys cluster just above and stop-loss sells just below round numbers. The paper links this to support/resistance reversals and trend continuation after breakouts.
- **Stop-loss orders contribute to short-lived cascades.** Osler, "Stop-Loss Orders and Price Cascades in Currency Markets" (NY Fed SR 150, 2002; later published). Source: https://www.newyorkfed.org/research/staff_reports/sr150. **[Established]** Trends are unusually fast when rates reach levels where stop-losses are documented to cluster. The stop-loss response exceeds the take-profit response and lasts longer. Results are statistically significant over hours, not days. The paper explicitly does not claim stops are the primary cause of large moves.
- **Order flow moves price.** Evans and Lyons (NBER w7317) argue order flow explains much exchange-rate variation. **[Unverified, snippet only]**

**Caveats [Inference]:**
- The data are one dealing bank, 1999-2000, a pre-electronic-ECN world. Retail-sized flows in 2026 EURUSD, with algorithmic liquidity provision, may not behave the same way.
- Round numbers (00, 50 levels) are the documented structure. This is *not* the same as swing highs/lows, "equal highs/lows", or FVG edges.
- The result is conditional on order locations Osler could observe. A retail trader sees only price, so the practical question is whether round-number proximity is predictive from price alone. It is a testable, simple feature, and better evidenced than most SMC concepts.

### 3b. Real, partly real, myth
| Claim | Verdict | Basis |
|---|---|---|
| Stop orders cluster near obvious levels, especially round numbers | **Real** [Established, Osler] | Dealer-bank order data |
| Triggering of clustered stops can accelerate moves for hours | **Real but modest** [Established, Osler] | Hours, not days; not the primary driver |
| Take-profit clusters produce reversals at levels | **Real** [Established, Osler] | Stronger at round numbers |
| "Banks/smart money deliberately hunt retail stops" | **Mostly myth / unproven** [Inference] | No source I opened shows deliberate targeting. Dealers see client orders and can trade ahead of them, but that is a conflict-of-interest and execution question, not evidence that price patterns are manipulated. Retail flow is a tiny share of EURUSD volume. |
| Order blocks = unfilled institutional orders resting at a candle | **Unsupported** [Inference] | No microstructure evidence I found. The 1b/1c controls found no edge at gap edges. |
| Liquidity sweeps (wick through equal highs then reversal) | **Mechanism plausible, unproven** [Inference] | Consistent with stop-run then take-profit reversals, but I found no test on FX. Definition depends on swings, which are lagged. |
| Last look lets liquidity providers manipulate price | **Different issue** | Last look is a real execution practice, not a price-prediction signal. The industry reports I saw: GFXC says no additional hold times for electronic spot FX, and the Code bars pre-hedging during last look except in agency capacity. Source: https://www.risk.net/node/7878436 (search snippet only, not opened) **[Unverified]**. Relevance to us: **last look and rejects are an execution-cost risk for a live scalper**, not an alpha source. |
| Dealer inventory management creates predictable reversals | **Theory only here** [Inference] | Standard microstructure idea. I opened no FX study that tests it at M1/M5. |

---

## 4. Open-source tooling

### 4a. `joshyattridge/smart-money-concepts` (`smartmoneyconcepts` on PyPI)
Repo: https://github.com/joshyattridge/smart-money-concepts (README read). Source code read: https://raw.githubusercontent.com/joshyattridge/smart-money-concepts/master/smartmoneyconcepts/smc.py (the fetch tool summarized the code; I did not read the file line by line, so treat the code quotes as the tool's extraction **[partially unverified]**).
- **License [Established]:** MIT per repository page. The page says "educational purposes only". No look-ahead or repainting warning in the README. Maintenance status not shown on the page I read (157 commits, 20 open issues, 9 open PRs).
- **API [Established]:** `swing_highs_lows(swing_length=50)`, `fvg`, `bos_choch`, `ob`, `liquidity`, `previous_high_low`, `sessions`, `retracements`.
- **Swing detection is non-causal [Established from README]:** a swing is "the highest high out of the swing_length amount of candles before and after". With the default 50, a pivot is not knowable for 50 bars but is labeled on its own bar.
- **Further look-ahead found in the code (per the fetch tool's reading of `smc.py`) [Unverified line-level]:**
  - `bos_choch` writes a signal to an earlier bar (`last_positions[-2]`) than the bar that confirms it, and a cleanup pass deletes earlier signals using later data.
  - `ob` writes the order block to an earlier row and stores a mitigation index that contains future information. The two mitigation branches are inconsistent (`close_index - 1` vs `close_index`).
  - `liquidity` uses the whole dataset's high-low range for its threshold (global look-ahead) and uses the first future bar that sweeps the range as the "swept" index. A `swept = 0` sentinel collides with a valid index 0.
- **FVG:** the README definition refers to "the next" candle, meaning it needs the third candle to exist. **[Inference]** If the output is stamped on the middle bar (the usual convention) it needs a shift of 1 to be causal, so check this in tests before use.

### 4b. Other tooling
Search results surfaced many TradingView Pine scripts (e.g. LuxAlgo-style SMC indicators) and MQL5 code. **[Unverified]** I did not audit any of them. Pine pivots (`ta.pivothigh`) are confirmed only `right` bars later, and some scripts are marketed as "non-repainting". Treat Pine as a *reference for the intended semantics* but not as a labeling source.

### 4c. Recommendation [Inference]
**Write our own causal detectors; do not reuse `smartmoneyconcepts` as a label source.** Reasons:
1. The concept-bottleneck design makes the labels the supervision signal. Look-ahead in the labels would be learned by the concept neurons, and a leaky neuron cannot be replicated live.
2. The package's swing definition cannot be made causal by a parameter. It needs a confirmation-delayed re-implementation, where the swing is stamped at its **confirmation bar** with the pivot bar and level stored as attributes.
3. The package is small enough to use as a *spec oracle*: reimplement, then compare outputs after shifting each package signal to its true confirmation bar. Differences in definitions are informative.
4. MIT licensing allows copying with attribution, so reuse of ideas or snippets is legally fine. The issue is correctness, not licensing.
5. Required test: a streaming-equivalence test. Run each detector on data truncated at t for every t and assert the output at t equals the output from the full-history batch run. This catches any look-ahead mechanically.

---

## 5. Concept-bottleneck models and concept-supervised time series

### 5a. Core references (all opened)
- **Koh et al. (2020), "Concept Bottleneck Models", ICML.** https://arxiv.org/abs/2007.04612 (abstract only; the PDF fetch returned 403). **[Established]** Predict concepts first, then predict the label from them. Users can intervene by editing predicted concepts at test time. Competitive with end-to-end on x-ray grading and bird identification, and accuracy improves when humans correct concepts. Training variants (independent, sequential, joint) are named in a secondary source I only saw as a snippet. **[Unverified from the primary source]**
- **Mahinpei et al. (2021), "Promises and Pitfalls of Black-Box Concept Learning Models".** https://ar5iv.labs.arxiv.org/html/2106.13314 **[Established]** Soft concept probabilities encode distribution information beyond the concept. On MNIST parity with no 4s or 5s, concepts gave 69% vs 50% chance. Sequential training still leaks. Random concepts leak, more concepts mean more leakage, and hard concepts can leak with enough of them. Extra unsupervised dimensions did not fix it. Recommendation: use the soft-vs-hard accuracy gap as a diagnostic.
- **"Leakage and Interpretability in Concept-Based Models" (2025).** https://arxiv.org/html/2504.14094v2 **[Established, first 100k characters read]** Distinguishes concept-to-task leakage from inter-concept leakage. Leakage appears in soft/logit models trained jointly, especially when concept supervision is weak. Incomplete concept sets push missing information into learned concepts. Hard, independently trained CBMs have near-zero leakage by construction. Mitigations: check that the concepts alone are predictive with a simple linear head, tune the concept-loss weight, avoid over-expressive encodings for binary concepts, treat unsupervised channels with suspicion, measure leakage routinely and compare to a black-box upper bound.

### 5b. Applicability to this project [Inference]
- **Fits well:** CBMs suit the goal. Concept labels come from rule-based detectors (free, large-scale), and interventions allow stress testing ("what if the model thinks there was a sweep").
- **Key difference from Koh et al.:** here the "concept labels" are deterministic functions of the input window, so a network can compute them exactly. The bottleneck therefore constrains *which* features reach the head, but nothing in the data says those features are predictive of returns. Based on section 1, the concepts may carry little signal, so the task head would then be starved. The 2025 paper's first mitigation, a linear-head check that the concepts predict the task, is therefore the first experiment to run, before building the network.
- **Incomplete-concept-set risk is high.** SMC lacks volatility, spread, time-of-day and session state. Under joint training with an incomplete concept set, the model will route that information through the concept neurons (concept-to-task leakage). Mitigation: add explicit non-SMC context features (session, ATR percentile, spread) as *separate, visible inputs* to the head, or as supervised concepts, rather than letting them hide in soft activations.
- **Practical recipe:** train concept encoders first (independent/sequential), use hard or thresholded concepts or low-dimensional bounded outputs, check leakage using the soft-vs-hard gap and by predicting held-out concepts from the bottleneck, and compare with a plain network on the same window as the upper bound. If the plain net wins, the concepts are not capturing the signal.
- **Time-series specifics.** I did not find, and did not open, any time-series concept-bottleneck paper, so there is no established failure-mode list for finance. Extra risks I can reason about (not found in sources): label leakage through causal-lag mismatch (detector output lags the bar it describes), non-stationarity of concept-to-return mapping, and class imbalance (most bars have no active concepts).

---

## 6. Practical EURUSD costs

### 6a. Commissions and spreads
- **Dukascopy commission [Established].** Source: https://www.dukascopy.com/europe/english/about/fee-schedule (read). JForex volume commission for currencies is quoted in USD per 1 million USD traded, charged on each opening or closing trade, tiered by deposit: 35 (<$5k), 33 ($5k+), 30 ($10k+), 25 ($25k+), 18 ($50k+), 16 ($250k+), 15 ($500k+), 14 ($1M+), 10 ($2M+), 5 ($3M+). MetaTrader 4 adds a per-lot charge on top (USD 8 down to USD 2 per round-turn lot by tier). The page lists no spreads.
  - **[Inference, arithmetic]** One pip on $1M of EURUSD is about $100. At $35 per $1M per side, a round turn is $70, which is 0.7 pip. At $18 per side it is 0.36 pip. At $14 per side it is 0.28 pip.
- **Spreads by session.** I found **no authoritative session-by-session raw-spread table**. What I saw are retail-oriented estimates: ECN/raw London-NY overlap about 0.0-0.2 pip, London 0.0-0.3, New York afternoon about 0.1-0.4, Asia about 0.3-0.8 with spikes to 1.5-2.0 pips. The one page I opened (https://fxnx.com/en/blog/eur-usd-efficiency-ratio-best-times-trade-low-spreads) gives 1.5-2.0 pips in Asia and 0.1-0.3 in London, but states no data source, period or broker, so it is a rough illustration only **[weak evidence]**. A Dukascopy press release (search snippet only) reported a 0.16 pip average during the European session in 2016 **[Unverified]**.
- **Best data source for us [Inference]:** we already hold Dukascopy tick bid/ask. Compute the empirical spread distribution by hour and session from our own data (median, 90th and 99th percentiles, and spread at news times). Historical Dukascopy quotes are indicative, and live fills will differ, notably through slippage and rejects.

### 6b. Minimum edge per trade [Inference, arithmetic]
Let c be round-turn cost in pips (spread crossed once at entry and once at exit if using market orders, plus commission), s the stop distance, and assume target = stop (R:R 1:1) with no other friction. The break-even win rate is `0.5 + c/(2s)`.
- Illustrative c: raw spread 0.2 pip crossed on both sides plus commission 0.4 pip (mid tier) is about 0.6 pip when liquid. Off-hours c can reach 1.0 to 1.5+ pips.
- With c = 0.6: s = 3 pips needs 60.0% wins; s = 5 pips needs 56.0%; s = 10 pips needs 53.0%; s = 20 pips needs 51.5%.
- With c = 1.2 (off-hours): s = 5 needs 62%; s = 10 needs 56%.
- **Expectancy framing:** the gross expected move per trade must exceed c. At c = 0.6 pip, a scalping system needs a gross edge of 0.6 pip per trade just to break even, before slippage. M1 EURUSD typical bar range is only on the order of 1-2 pips in active hours (my rough estimate, not sourced), so costs consume a large fraction of the per-trade opportunity. This is why M1 scalping is the hardest regime in the project. M5 entries with M15-H1 holding horizons dilute costs.
- **Additional live frictions not in the numbers above [Inference]:** slippage on stops, latency, last-look rejects and re-quotes (the Risk.net item above, not opened), swap on overnight holds, and widened spreads at rollover and news.

---

## Bottom line for this project

1. **No credible published evidence that SMC concepts predict EURUSD returns.** The only controlled tests I found (a vendor study with matched controls and an anonymous placebo script) are null for FVGs. The one journal paper (gold, H1) shows moderate accuracy (49-53% win rates) and gives no held-out returns. Treat every SMC concept as unproven until it beats a matched placebo in our own data.
2. **Best-supported microstructure ingredient is round-number order clustering** (Osler), with hour-scale effects. It is simple and cheap to add as a feature (distance to the nearest 00/50 level), and its evidence is stronger than for most ICT constructs. "Banks hunt retail stops" is not supported by anything I opened.
3. **FX technical-rule profits decayed after the early 1990s** (Neely et al.: Sharpe about 0.9 to about 0.0 for uniform rules). All of this is daily-frequency evidence. Assume that publicly taught patterns have had their edge competed away.
4. **Do not use `smartmoneyconcepts` as a label source.** Its swing detector centers a 100-bar window on the pivot, and per the code reading `bos_choch`, `ob` and `liquidity` backdate signals and use future data. Write causal detectors that stamp events at their confirmation bar, and enforce a truncation-equivalence test (output at t is identical whether or not later data exists). MIT licensing permits reuse of ideas.
5. **Concept bottlenecks are applicable, but the first experiment is whether the concepts carry any signal.** Run a linear head on the causal concept features against forward returns, with placebo features, before building the network. If a plain network beats it by a wide margin, the concepts are not the signal.
6. **Control concept leakage.** The concept set is incomplete (no session, volatility or spread concepts), which is a documented leakage cause. Train concepts independently or sequentially, prefer hard or bounded concept outputs, add non-SMC context as explicit inputs, and report the soft-versus-hard gap.
7. **Costs dominate at M1.** With Dukascopy commission of about 0.3 to 0.7 pip round trip plus 0.1 to 0.3 pip spread when liquid (more off-hours), a 1:1 scalper with a 5-pip stop needs roughly a 56-58% win rate. M5 entries with M15-H1 targets are far more forgiving. Measure real spread by session from our own tick data.
8. **Count trials from day one.** Log every detector parameterization and model variant, and report deflated Sharpe, PBO (CSCV) and an SPA test against a random-entry placebo, with a never-touched final holdout. This is the main protection against fooling ourselves, as the SMC literature repeatedly did.
9. **Be careful with the original sources.** Several items above are marked [Unverified], notably the Hsu-Taylor-Wang results, the formulas for White, Hansen, DSR and PBO, the Evans-Lyons results, and last-look claims, because I only saw search snippets. Re-read the primary papers before citing them in a deliverable.
