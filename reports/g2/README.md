# Gate 2 verdict (TEMPLATE: no results exist yet)

Status: runner and aggregator built and tested on synthetic data only (`src/tcn_alpha/research/g2.py`, `g2_report.py`;
tests `tests/research/test_g2.py`). The real run is launched by the lead after the fixes merge; this file is then
replaced by `g2.render(g2.aggregate(run_dir))`. Nothing below is a result.

Pre-registration: d-d3c6, amended by d-0c31; interpretations d-df29 and d-1eb3. Thresholds may not change without a new
user decision citing them.

## Planned layout of the rendered report

1. Outcome line (GO / PIVOT / STOP / UNMAPPED) with its reason, then the user decisions applied:
   GO = rule 1 AND at least 3 of rules 2-5 with rule 2 required (d-bfa3); PIVOT = a surviving
   bucket AND the directional test (d-e7e2); uncovered combinations are UNMAPPED and the user decides.
2. One table: rule, pre-registered wording (verbatim), measured statistic, threshold, PASS / FAIL, for rules 1-5 and the
   pivot test.
3. Rule 2 DSR of record: final N (every trial in the log), SR variance = larger of the 5 variants' differential-Sharpe
   variance and the pooled per-trade-R trial variance, T_eff; all 5 variants; in-run DSR shown as provisional.
4. Descriptive section (informational, not tests): candidate counts, share overlapping in time and the share a
   one-position account could take, mean R after costs, era counts, minimum detectable effect for rules 1 and 2.
5. Provenance: code sha, run_id, manifest sha256, trial log path and line count, decision ids.

## Run

    run_all(run_dir)     # order P2.6 -> P2.5 -> P2.7; fresh run_dir/g2_trials.jsonl (refuses if it exists)
    aggregate(run_dir)   # recomputes the DSR of record after all runs
    render(verdict)      # markdown for this file
