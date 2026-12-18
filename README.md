# tcn-alpha

A small, interpretable machine-learning system for trading **EURUSD**. It uses Smart Money Concepts
(SMC/ICT) as its vocabulary and tries to prove, with rigorous statistics, whether those concepts
carry any edge after costs before risking money.

> **Living document.** The [Status](#status) section is updated whenever a work package merges into
> `main` (see `AGENTS.md`, step 5). Deep detail lives in [`docs/`](docs/) and [`research/`](research/).

## What kind of model this is

It's a **meta-labeling ensemble built around a concept-bottleneck network**. It doesn't scan prices
freely for patterns. Rule-based SMC detectors propose trades, and the model only decides **whether
to take each one and how large**.

```
OANDA 5-second bid/ask candles (EURUSD 2010→)
  → bars M1…W (bid/ask/mid + spread, 17:00 New York trading day)
  → causal SMC detectors: swings, structure (BOS/CHoCH), displacement, FVG, order blocks,
    liquidity levels and sweeps, dealing range, sessions/killzones, news
  → setup generator: HTF bias → liquidity sweep → CHoCH/BOS with displacement → return into OB/FVG
  → triple-barrier labels: stop beyond the sweep, target at the opposing liquidity
  → models ─┬─ concept-bottleneck TCN (~20–100k params)
            ├─ LightGBM on the concept features
            └─ logistic baseline
  → stacker on out-of-sample predictions → calibration → fractional-Kelly sizing → risk layer
  → one shared code path for backtest and OANDA live trading
```

- **Concept-bottleneck TCN.** A small temporal convolutional net. Its middle layer has one unit per SMC
  concept (BOS, CHoCH, sweep, in-FVG, displacement, …), and each unit is trained to match a
  detector's label. The decision head only sees those concept units plus explicit context (session,
  volatility regime, spread). Its output is **P(take-profit before stop-loss)** for a proposed setup.
  The concept encoder may be pre-trained on GBPUSD and USDJPY, but every decision and evaluation is
  EURUSD-only.
- **Why this shape.** Forcing the network through known concepts keeps it small, inspectable (you can
  check whether the "FVG unit" fires on FVGs) and hard to overfit. An **unconstrained network of the
  same size** is trained alongside as an upper bound. If it clearly beats the bottleneck model, the
  SMC concepts are not where the signal is.
- **Honest prior.** The research ([`research/smc/`](research/smc/)) found no peer-reviewed evidence
  that SMC concepts have an edge on EURUSD. The best-supported effects are timing (sessions, news)
  and order clustering at round numbers. The project is built to discover "no edge" cheaply, not to
  assume one exists.
- **Proposed extension (not on the roadmap yet).** A "self-discovery" model that is never told SMC,
  pretrained to predict future high/low ranges and then probed for ICT-like features, to compare
  against the supervised bottleneck.

## How results are kept honest

- **Causal detectors only.** Every event is stamped with `known_at`, the bar where it first became
  knowable. A truncation test (T1) proves no detector uses future bars.
- **Sealed holdout.** Data is split into development 2010–2021, validation 2022–2023, and a **sealed
  holdout 2024–2026**. Loaders refuse sealed dates, and the holdout can be opened exactly once, after
  Gate 4.
- **Purged, embargoed walk-forward CV.** Every experiment is logged as a trial. Results are judged by
  deflated Sharpe ratio, probability of backtest overfitting (PBO), and an SPA test against
  random-entry and placebo-zone baselines, net of OANDA spreads.
- **User gates G0–G7.** Each phase ends with an explicit go/no-go from the project owner.

## Status

_Last updated: 2026-12-18 · `main` after the G2 run, Phase 4 prep and P4.6 · 924 tests passing, 4 skipped_

| Phase | State |
|---|---|
| 0 · Data | **Done. Gate 0 approved.** OANDA S5 bid/ask 2010–2026 for 3 pairs, QA clean, FXCM cross-check median 0.0 pip, in-session bars filed by ts_close year. |
| 3 · Validation harness | **Done. Gate 3 approved.** Purged walk-forward CV, trial log, DSR/PBO/SPA, synthetic verification. |
| 1 · Detectors | **Done. Gate 1 approved.** 11 causal detectors; 5-reviewer adversarial audit found 0 look-ahead leaks; strengthened T1 (determinism + structural cuts + fork) passes 11/11 on rebuilt bars; evidence in `reports/detectors/`. |
| 2 · Setups, labels, raw edge | **Real dev-data run done (2010–2021, 813 trials): verdict UNMAPPED, awaiting the user's Gate 2 decision.** Rule 1 (concepts beat placebo features) FAIL, rule 2 (setups beat random entries) FAIL, rules 3–5 (zones beat random zones, PBO 0.05, same sign across 2013) PASS; pivot FAIL (14/20 volatility buckets survive, 0/2 directional tests). Every variant loses 0.16–0.20 R/trade after costs. Report: `reports/g2/README.md`. |
| 4 · Models | Code merged, tested on synthetic data only: dataset builder, logistic/LightGBM baselines (LightGBM not installed yet; after G2), concept-bottleneck TCN, same-size unconstrained net, ensemble/calibration/sizing (P4.1–P4.5 prep), Modal runner (P4.6). **No real-data fits until the user decides Gate 2.** |
| Live track | L.1 streaming, L.2 risk/execution and L.3 drift monitoring (fill slippage, signal agreement, broker reconciliation, daily report) merged. Practice run (P6.1) waits on Gate 5. |
| 5–7 · Holdout, practice, live | Not started. |

Live per-work-package status: `scripts/brain wp list`. Decisions: `scripts/brain read Decisions`.

## Repository map

| Path | What |
|---|---|
| `src/tcn_alpha/data/` | OANDA client, raw store, candles, bars, QA, news, splits + holdout guard |
| `src/tcn_alpha/smc/` | Detector framework (`core.py`, `testing.py`) and the causal detectors |
| `src/tcn_alpha/validation/` | Trial log, purged walk-forward CV, DSR/PBO/SPA, synthetic harness checks |
| `src/tcn_alpha/viz/` | Chart viewer: bars plus detector events, drawn at `known_at` |
| `src/tcn_alpha/research/` | Dev-data pipeline, baselines, experiments, premise test, Gate 2 runner (`g2.py`) |
| `src/tcn_alpha/models/` | Phase 4 models: dataset contract, logit/LightGBM, concept-bottleneck TCN, ensemble, sizing |
| `src/tcn_alpha/infra/` | Modal runner for parallel walk-forward jobs |
| `docs/PLAN.md` | Master plan: architecture, model, anti-overfitting stack, phases |
| `docs/smc-spec.md` | Detector spec: causal rules, parameters, settled user decisions |
| `docs/ROADMAP.md`, `docs/roadmap.toml` | Work packages, dependencies, gates |
| `research/smc/` | SMC concept research and importance ranking (start with `README.md`) |
| `reports/` | Generated reports (harness verification, data QA, …) |
| `AGENTS.md` | How agents collaborate: brain, claims, branches, subagents |

## Quick start

```sh
# Python 3.12+. uv is the intended runner; plain pip works too.
pip install -e ".[dev]"
cp .env.template .env               # add OANDA practice credentials
python -m pytest -q                 # full test suite

tcn-data download ...               # fetch raw OANDA S5 candles (resumable); see `tcn-data -h`
tcn-data build ...                  # decode raw days into monthly parquet
python -m tcn_alpha.viz --tf M15 --start 2010-03-01 --end 2010-03-03 --out chart.html
```

Market data lives in the git-ignored `data/` directory, shared by all worktrees.

## How work happens here

Several AI agents work in parallel, each on its own branch and worktree. They coordinate through a
shared, self-compacting **brain** (`scripts/brain`) and a work-package roadmap. One integrator merges
reviewed work into `main`, and only the project owner approves gates. See [`AGENTS.md`](AGENTS.md).
