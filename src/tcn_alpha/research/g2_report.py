"""Gate 2 report pieces: pre-registered wording, descriptive (NOT test) statistics, provenance, markdown render.

Split out of g2.py (which scores the rules). Nothing here decides a rule. Descriptives are informational only.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import subprocess
from pathlib import Path
from statistics import NormalDist

import numpy as np
import polars as pl

from tcn_alpha.research import baselines as bl

DECISIONS = {
    "d-d3c6": "G2 PRE-REGISTRATION", "d-0c31": "G2 PRE-REGISTRATION AMENDMENT", "d-df29": "weekend-exit interpretation",
    "d-1eb3": "G2 method interpretations", "d-bfa3": "G2 'mostly' (rule 2 required)", "d-e7e2": "G2 outcome mapping, UNMAPPED, run order",
}
# Pre-registered wording, verbatim from d-d3c6 (rules 1-5) and d-0c31 (d) (pivot test).
WORDING = {
    "rule1": "(1) PREMISE P2.7: model on causal SMC concept features beats matched placebo features out-of-sample, "
             "significant after deflation for all variants tried.",
    "rule2": "(2) P2.5: rule-only SMC setups beat random entries with identical exits and OANDA costs on >=60% of "
             "walk-forward folds, with significant Deflated Sharpe.",
    "rule3": "(3) P2.5: SMC zones (OB/FVG) beat matched random zones.",
    "rule4": "(4) PBO < 0.5 across strategy variants.",
    "rule5": "(5) Same sign before and after 2013 (data-era break).",
    "pivot": "PIVOT TEST: 'survives' = mean |move| >= 1.5x round-trip cost with BH-corrected q<0.05, plus one directional "
             "test (trade the first move after the session open) net of exec costs.",
}
MOSTLY_NOTE = ("'MOSTLY' (user decision d-bfa3): GO requires rule 1 to pass AND at least 3 of rules 2-5 to pass, with rule 2 "
               "(beats matched random entries) among them. Rule 5 is judged only over the rules among 1-3 that pass.")
PIVOT_NOTE = ("PIVOT (user decision d-e7e2): requires BOTH a time/volatility bucket surviving AND the directional London-open "
              "test surviving. Combinations not covered by GO/PIVOT/STOP are reported as UNMAPPED; the user decides.")


def _git(*a: str) -> str:
    try:
        return subprocess.run(["git", *a], cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def provenance(run_dir: Path, manifest: dict, log_path: Path) -> dict:
    mf = run_dir / "manifest.json"
    lines = sum(1 for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()) if log_path.exists() else 0
    return {"code_git_sha": _git("rev-parse", "HEAD"), "code_dirty": _git("status", "--porcelain", "--", ".") != "",
            "run_id": manifest.get("run_id"), "manifest_git_sha": manifest.get("git_sha"),
            "manifest_sha256": hashlib.sha256(mf.read_bytes()).hexdigest(), "trial_log": str(log_path),
            "trial_log_lines": lines, "decisions": dict(DECISIONS)}


def overlap_stats(usable: pl.DataFrame) -> dict:
    """Share of trades overlapping another trade in time, and the share a one-position-at-a-time account could take
    (greedy by t0: take a trade if its t0 >= the last taken trade's t1). One pair (EUR_USD), so overlap is per pair."""
    n = usable.height
    if n == 0:
        return {"n": 0, "share_overlapping": math.nan, "share_takeable_one_position": math.nan}
    u = usable.sort("t0", "candidate_id") if "candidate_id" in usable.columns else usable.sort("t0")
    t0, t1 = (u[c].dt.epoch("us").to_numpy() for c in ("t0", "t1"))
    prev_max = np.concatenate(([np.iinfo(np.int64).min], np.maximum.accumulate(t1)[:-1]))
    ov = (t0 < prev_max) | np.concatenate((t0[1:] < t1[:-1], [False]))
    taken, last = 0, np.iinfo(np.int64).min
    for a, z in zip(t0, t1):
        if a >= last:
            taken, last = taken + 1, z
    return {"n": n, "share_overlapping": float(ov.mean()), "share_takeable_one_position": taken / n}


def mde_sr(sr0: float, t_eff: float, *, alpha: float = bl.ALPHA, power: float = 0.8) -> float:
    """Normal-approximation minimum detectable Sharpe: SR needed to clear SR0 by z(1-alpha) at `power`
    (ignores skew/kurtosis). Informational."""
    z = NormalDist().inv_cdf
    return sr0 + (z(1 - alpha) + z(power)) / math.sqrt(max(t_eff - 1.0, 1.0))


def descriptives(labeled: dict[str, pl.DataFrame], manifest: dict, mde: dict) -> dict:
    """Per variant: candidate and usable counts, mean R after costs, era counts, overlap. NOT tests."""
    out = {}
    for v, df in labeled.items():
        usable, excl = bl.split_usable(df)
        era = {"pre": int(usable.filter(pl.col("known_at") < bl.ERA_CUT).height),
               "post": int(usable.filter(pl.col("known_at") >= bl.ERA_CUT).height)}
        out[v] = {"candidates": df.height, "usable": usable.height, "exclusions": excl,
                  "mean_R_after_costs": float(usable["ret_R"].mean()) if usable.height else math.nan, "era_trades": era,
                  **overlap_stats(usable)}
    return {"informational_only": True, "variants": out, "mde": mde}


def _f(x, nd: int = 3) -> str:
    return bl._f(x, nd)


def render(verdict) -> str:
    """Markdown for reports/g2/README.md from a G2Verdict (or its dict)."""
    v = dataclasses.asdict(verdict) if dataclasses.is_dataclass(verdict) else verdict
    o = [f"# Gate 2 verdict: {v['outcome']}", "", f"Reason: {v['outcome_reason']}", "",
         f"> {MOSTLY_NOTE}", ">", f"> {PIVOT_NOTE}", "", "## Pre-registered rules (dev years 2010-2021)", "",
         bl.md_table(["rule", "pre-registered wording", "measured", "threshold", "result"],
                     [[r["id"], r["wording"], r["measured"], r["threshold"], _pf(r["passed"])] for r in [*v["rules"], v["pivot"]]]),
         "", f"Outcome: **{v['outcome']}**. Rules 2-5 passing: {v['n_pass_2to5']} of 4; rule 1 {_pf(v['rules'][0]['passed'])}; "
         f"pivot test {_pf(v['pivot']['passed'])}.", "", "## Rule 2 DSR of record (recomputed after all runs, d-1eb3)", ""]
    d = v["dsr_record"]
    o += [f"N = {d['n_trials']} trials in the final log; SR variance = max(variant differentials {_f(d['var_variants'])}, "
          f"pooled per-trade-R trials {_f(d['var_pooled'])}) = {_f(d['sr_variance'])} ({d['source']}).", "",
          bl.md_table(["variant", "pairs", "T_eff", "SR/trade", "SR0", "DSR (record)", "DSR (in-run, provisional)", "fold wins", "rule 2"],
                      [[x["variant"], x["n_pairs"], x["t_eff"], x["sr"], x["sr0"], x["dsr"], x["dsr_inrun"],
                        f"{x['wins']}/{x['n_valid']}", _pf(x["rule2"])] for x in v["variants"]]), "",
          "Per variant, rules 3 and 5 (primary variant is the one scored above):", "",
          bl.md_table(["variant", "rule 3 SPA p", "rule 3", "era diff pre (R)", "era diff post (R)", "same sign (rand)", "same sign (zone)"],
                      [[x["variant"], x["r3_p"], _pf(x["rule3"]), x["era_pre"], x["era_post"], x["same_sign_random"], x["same_sign_zone"]]
                       for x in v["variants"]]), "", "## Descriptive (informational, NOT tests)", ""]
    ds = v["descriptive"]
    o += [bl.md_table(["variant", "candidates", "usable", "mean R (after costs)", "trades pre-2013", "trades 2013+",
                       "share overlapping", "one-position share"],
                      [[k, x["candidates"], x["usable"], x["mean_R_after_costs"], x["era_trades"]["pre"], x["era_trades"]["post"],
                        x["share_overlapping"], x["share_takeable_one_position"]] for k, x in ds["variants"].items()]), "",
          *[f"- {k}: {m}" for k, m in ds["mde"].items()], "", "## Provenance", ""]
    p = v["provenance"]
    o += [f"- code git sha: {p['code_git_sha']}{' (dirty)' if p['code_dirty'] else ''}; pipeline sha in manifest: {p['manifest_git_sha']}",
          f"- run_id: {p['run_id']}; manifest sha256: {p['manifest_sha256']}",
          f"- trial log: {p['trial_log']} ({p['trial_log_lines']} lines)",
          *[f"- {k}: {n}" for k, n in p["decisions"].items()], ""]
    return "\n".join(o)


def _pf(ok) -> str:
    return "NOT RUN" if ok is None else ("PASS" if ok else "FAIL")

