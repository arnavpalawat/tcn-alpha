# reports/premise

Output of the P2.7 premise test (`src/tcn_alpha/research/premise.py`, spec §10 experiments 1 and 5): does a linear
head on causal SMC concept features beat the same head on placebo features at predicting triple-barrier outcomes,
and do FVG/OB zones beat matched random zones? This decides the concept-bottleneck premise at Gate 2.

Nothing here is generated yet. The harness was built and tested on synthetic data only; the real run waits for
Gate 1 (detector sign-off) and P2.3 (setups), then:

```
python -m tcn_alpha.research.premise --instrument EUR_USD --tf M5 --start 2010-03-01 --end 2022-01-01 \
    --candidates <labelled candidates parquet> --out reports/premise/report.md
```

It writes `report.md` and `report.json` (verdict, per-fold metrics, zone results) and one trial-log line per
variant x head (experiment `premise_test`). Development years only; the holdout is never loaded.
