# tcn-alpha — Master Plan

> Status: **Draft v1** (2026-12-17). Living document — update it when a decision changes.
> Goal: a cheaply trainable, SMC-aware deep-learning ensemble that trades EURUSD live via OANDA.

---

## 1. Decisions made

| Area | Decision |
|---|---|
| Instrument | EURUSD |
| Primary data | OANDA v20 S5 bid/ask candles (the live venue; available from 2005), from 2010 on |
| Cross-check data | Dukascopy ticks (manual browser download; scripted access is rate-limited) and HistData M1 — QA only |
| Instruments | EURUSD (training head + all evaluation); GBPUSD, USDJPY for concept-layer pre-training only |
| News v1 | Fixed schedule of major recurring events (NFP, CPI, FOMC, ECB); point-in-time calendar deferred |
| Data location | Gitignored `data/` in the main checkout root, shared by all worktrees |
| SMC concepts in scope | Market structure (swings, BOS, CHoCH, HTF bias) · Liquidity & sweeps (EQH/EQL, session/day highs-lows) · Order blocks / breakers · FVG + premium/discount/OTE |
| SMC definitions | Being researched by a separate agent → must land as `docs/smc-spec.md` |
| Style | Intraday multi-TF (H4/H1 bias, M15/M5 entries, killzones) **and** scalping (M1) |
| Exits / labels | Structural SL (beyond sweep wick / OB), TP at opposing liquidity, triple-barrier label with time limit |
| Model | Concept-bottleneck TCN ensemble scoring rule-generated setups (meta-labeling) |
| Broker | OANDA (v20 REST + streaming) |
| Compute | Apple Silicon Mac (PyTorch MPS) + ~$30 Modal credit for parallel validation runs |
| End goal | Live trading |

---

## 2. Core idea

Rule-based SMC detectors generate **candidate setups**, e.g. HTF bias bullish → liquidity sweep → CHoCH → return into OB/FVG inside a killzone.
A small **concept bottleneck network** reads the price window around each candidate. Its middle layer contains one neuron per SMC concept, each supervised by detector labels, so the net actually learns to recognize them. Its output is **P(TP hit before SL)**.
An ensemble of these nets plus a gradient-boosted tree baseline decides **whether to take the trade and how large** — it never searches price data freely for patterns. That constraint is the primary defence against overfitting.

---

## 3. Architecture

```
OANDA S5 bid/ask ─► clean/QA ─► bid/ask bars (M1…H4, DST-aware NY time)
                                     │
                     SMC detectors (causal, Numba)  ◄── docs/smc-spec.md
                                     │
                 setup generator ─► triple-barrier labels (structural SL / liquidity TP)
                                     │
            ┌────────────────────────┼──────────────────────────┐
     Concept-bottleneck TCNs   LightGBM on concept features   Logistic baseline
            └──────────── stacker (fit on out-of-sample predictions only) ───┘
                                     │
                 calibration ─► sizing (fractional Kelly, capped) ─► risk layer
                                     │
           event-driven bid/ask backtester  ═══ same code path ═══  OANDA v20 live
```

**Key invariant:** feature, detector and model code is *one code path* shared by backtest and live. Divergence here silently breaks live performance.

---

## 4. Model design

- **Inputs:** multi-TF windows (H4/H1 context, M15/M5 entry; M1 for scalping). All features scale-free: returns and ranges in ATR units, wick ratios, distance to structural levels in ATR units, session/time encodings, spread.
- **Concept layer:** small TCN / 1D-CNN (~20–100k params) → ~10–20 concept units (BOS↑/↓, CHoCH, swept EQH/EQL, in-OB, in-unfilled-FVG, premium/discount, …). Each unit has an auxiliary loss against its detector label.
  - Mechanical concepts (e.g. 3-bar FVG) may be **hard-wired as fixed conv kernels**.
  - Fuzzy concepts (displacement quality, OB validity) are learned with supervision.
- **Decision head:** sees only concept units + minimal context (session, volatility regime, spread).
  `loss = outcome_loss + λ · concept_loss`
- **Interpretability check:** visually confirm concept neurons fire where detectors do; a decision leaning on a concept that misfires is an overfitting warning.
- **Ensemble:** 5–10 nets (varying seed, training window, entry TF) + LightGBM + logistic baseline. Stack via simple average or logistic stacker fit on OOS predictions only. **High disagreement → abstain.**
- **Sizing:** isotonic calibration on OOS predictions → fractional Kelly, hard-capped.

---

## 5. Anti-overfitting stack

1. **Structural:** meta-labeling + concept bottleneck = few degrees of freedom, tied to a pre-stated hypothesis.
2. **No look-ahead:** every detector has a **truncation test** — values computed on data cut at bar *t* must equal values at *t* computed on full data (catches repainting swings/OBs).
3. **Validation:** purged + embargoed walk-forward CV; sample-uniqueness weights for overlapping labels; **sealed holdout opened exactly once**.
4. **Honest statistics:** log every experiment and trial; evaluate with **Deflated Sharpe Ratio** and **Probability of Backtest Overfitting**.
5. **Baselines to beat after costs:**
   - Random entries with identical exits (do SMC entries add anything?)
   - Rule-only SMC strategy (does ML add anything?)
   - LightGBM alone (is the deep net worth it?)
6. **Robustness:** regime splits (2008, 2014–15 ECB QE, 2020, 2022 hikes); 1.5–2× spread stress; parameter plateaus not peaks; calibration curves.
7. **Model hygiene:** small widths, weight decay, dropout, early stopping on purged validation folds, ensemble averaging.

---

## 6. Phases & gates

Each phase ends with a gate the user approves before the next begins.

| # | Phase | Gate |
|---|---|---|
| 0 | Scaffold (uv, Python 3.12, Polars/Parquet, pytest); download OANDA S5 bid/ask (raw + manifest); QA (gaps, spikes, DST); build bid/ask bars; spot-check vs Dukascopy/HistData | Data QA report; cross-source difference measured |
| 1 | Implement SMC detectors from `docs/smc-spec.md` + truncation tests | User signs off on detector output on charts |
| 2 | Setup generator, triple-barrier labels, rule-only backtest, random-entry baseline | Raw edge known (even if negative) |
| 3 | Validation harness: purged WF-CV, trial log, DSR/PBO, sealed holdout — **before any model** | Harness verified on synthetic data with known edge / no edge |
| 4 | LightGBM → concept-bottleneck TCN → ensemble + sizing + calibration | Beats all baselines after costs on most folds; DSR significant |
| 5 | Open sealed holdout once | Go / no-go |
| 6 | OANDA practice account, 2–3 months; live-vs-backtest drift monitoring | Fills and slippage match backtest assumptions |
| 7 | Live at minimum size; hard risk limits, kill switch, news blackout | Expectancy holds |

**Scalping** is a separate branch after phase 4: M1 entries with S5-level costs (OANDA spreads).

---

## 7. Proposed stack & repo layout

- Python 3.12, `uv`, Polars + Parquet (DuckDB for ad-hoc queries), Numba for detectors
- PyTorch (MPS locally), LightGBM, Optuna (trial count feeds DSR), lightweight experiment tracking (MLflow or file-based)
- Modal for parallel walk-forward × ensemble runs
- OANDA v20 API for candles, streaming and execution

```
tcn-alpha/
  docs/            PLAN.md, smc-spec.md, decision records
  src/tcn_alpha/
    data/          download, QA, bar building
    smc/           causal detectors
    labels/        setups, triple barrier
    validation/    purged CV, DSR/PBO, holdout guard
    models/        concept-bottleneck TCN, GBM, stacker
    backtest/      event-driven bid/ask simulator
    live/          OANDA adapter, risk layer
  tests/           truncation/causality tests, harness tests
```

---

## 8. Known tensions

1. **Scalping vs OANDA spreads.** OANDA's EURUSD spread is wider than ECN brokers'. Scalping must pass an explicit cost gate measured against OANDA's own bid/ask history; if it fails, intraday continues and scalping is dropped.
2. **SMC spec is load-bearing.** Detectors, labels, concept neurons and setups all derive from it. The spec must be **causal** (when exactly a concept counts as confirmed), **parameterized** (swing lookback, equal-high tolerance, displacement threshold), and cover **edge cases**.
3. **There may be no edge.** That's a valid outcome; the baselines and gates exist to discover it in phases 2–5, not with real money.

---

## 9. Open questions

1. Will the SMC research land in `docs/smc-spec.md` as causal, parameterized rules?
2. Data split — e.g. 2010–2021 development, 2022–2023 validation, 2024–2026 sealed holdout?
3. Account size, risk per trade (e.g. 0.25–0.5%), and jurisdiction (sets OANDA leverage limits)?
4. Live kill criteria — what drawdown or divergence from backtest stops trading automatically?
