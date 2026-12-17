# SMC concept rating rubric

Every concept file in `research/smc/` scores each concept on the same four axes (1–5) so the
scores can be compared and merged into one ranking in `README.md`.

Project context the scores are for: an ML model trading **EURUSD intraday (H4/H1 bias, M15/M5
entries) and scalping (M1/M5)**, trained on **Dukascopy bid/ask tick data**, and aimed at **live
trading**. The planned model is a small *concept-bottleneck* network: some neurons are supervised
to recognize SMC concepts, using rule-based causal detectors as labels.

| Axis | Question | 1 | 3 | 5 |
|---|---|---|---|---|
| **P — Practitioner weight** | How central is it to how SMC/ICT traders actually make decisions? | Niche or optional | Common confluence | Core to almost every setup |
| **E — Evidence** | Is there evidence beyond anecdote that it predicts price (academic studies, market-microstructure logic, reproducible backtests)? | Anecdote or marketing only | Plausible mechanism, mixed or indirect evidence | Documented effect in studies or robust public backtests |
| **D — Definability** | Can it be defined precisely and **causally** (no look-ahead or repainting) from OHLC/tick data? | Subjective, discretionary | Definable but with many free parameters or a confirmation lag | Crisp, parameter-light, causal |
| **F — Fit for this project** | How useful is it for EURUSD intraday/scalping and as a concept neuron or feature? | Little signal at these timeframes or redundant | Useful as context | Likely high-signal and non-redundant |

**Composite** = `0.20·P + 0.30·E + 0.25·D + 0.25·F` (range 1–5). Evidence and definability carry the
most weight because the goal is an edge that survives a backtest, not popularity.

**Tier**: S ≥ 4.0 · A 3.4–3.99 · B 2.8–3.39 · C < 2.8.

Each concept entry must contain:
1. A one-line definition, then a **precise causal rule** (pseudo-code or exact conditions, its parameters, and its confirmation lag).
2. The **mechanism**: why it might work (order flow, stop clustering, institutional execution) and how strong that mechanism is.
3. **Evidence**, with sources linked. Say plainly when none exists.
4. **Pitfalls**: look-ahead, repainting, parameter sensitivity, and overlap with other concepts.
5. The **scores** `P/E/D/F → composite → tier`, with one sentence justifying each score.
