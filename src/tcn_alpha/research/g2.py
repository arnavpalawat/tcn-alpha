"""Gate 2 runner + aggregator (d-d3c6, d-0c31, d-df29, d-1eb3). Scores the pre-registered criteria exactly as recorded.

    run_all(run_dir)    one fresh trial log under run_dir; P2.6 (+ time/vol PIVOT), P2.5 x 5 variants, P2.7 premise
    aggregate(run_dir)  rules 1-5 + pivot + outcome, DSR of record recomputed AFTER all runs (final N)
    render(verdict)     markdown for reports/g2/README.md

Real runs are launched by the lead only (development data through the splits guard). Module APIs are reached through
the adapters in g2_adapters.py (P2.6 + pivot, P2.7 premise, P2.5 x 5 variants).
Results land in run_dir/results/{p2_6,p2_7,p2_5/<variant>}/ and run_dir/results/run_info.json (complete marker).
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from tcn_alpha.research import baselines as bl
from tcn_alpha.research import g2_adapters as ad
from tcn_alpha.research import g2_report as rep
from tcn_alpha.validation import stats, trials

render = rep.render
LOG_NAME = "g2_trials.jsonl"
PRIMARY = ad.PRIMARY
ORDER = ("p2_6", "p2_5", "p2_7")  # d-e7e2: premise last, prior_trials = trials already in the log
MOSTLY_MIN = 3  # d-bfa3: GO needs rule 1 AND >= 3 of rules 2-5, rule 2 among them
DEV_YEARS = range(2010, 2022)  # d-d3c6: judged on development years 2010-2021 only
_rj, _wj = ad.read_json, ad.write_json


_STEPS = {"p2_6": ad.p26, "p2_7": ad.p27, "p2_5": ad.p25}


def run_all(run_dir, *, log_path=None, order=ORDER, premise_variants=(PRIMARY,), k_draws: int = 200, seed: int = 0,
            engine_check: bool = True) -> Path:
    """Run every Gate 2 experiment into ONE fresh trial log. Refuses if the log exists, or lies outside run_dir."""
    from tcn_alpha.research import pipeline
    rd = Path(run_dir)
    log = Path(log_path) if log_path else rd / LOG_NAME
    if log.exists():
        raise FileExistsError(f"{log} exists: the Gate 2 log of record must be fresh (d-1eb3 (4)); rehearse with a scratch run_dir")
    if rd.resolve() not in log.resolve().parents:
        raise ValueError(f"trial log {log} must live under the run dir {rd}")
    if sorted(order) != sorted(_STEPS):
        raise ValueError(f"order must be a permutation of {sorted(_STEPS)}, got {list(order)}")
    res = rd / "results"
    if res.exists() and any(res.iterdir()):
        raise FileExistsError(f"{res} is not empty: stale results (e.g. a rehearsal p2_7/*.json) would be scored; use a fresh run_dir")
    man = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    if set(man["variants"]) != set(pipeline.VARIANTS):
        raise ValueError(f"manifest variants {sorted(man['variants'])} != pre-registered {sorted(pipeline.VARIANTS)}")
    if list(man.get("years", [])) != list(DEV_YEARS):
        raise ValueError(f"manifest years {man.get('years')} != pre-registered development years {list(DEV_YEARS)} (d-d3c6)")
    ctx = ad.Ctx(rd, man, log, seed, k_draws, tuple(premise_variants), engine_check)
    info = {"order": list(order), "log_path": str(log), "started": dt.datetime.now(dt.timezone.utc).isoformat(),
            "seed": seed, "k_draws": k_draws, "premise_variants": list(premise_variants), "complete": False, "done": []}
    for name in order:
        _STEPS[name](ctx)
        info["done"].append(name)
        _wj(rd / "results" / "run_info.json", info)
    _wj(rd / "results" / "run_info.json", {**info, "complete": True, "n_trials": trials.count_trials(log_path=log, strict=True)})
    return log


# ---- aggregator ---------------------------------------------------------------------------------
@dataclass
class RuleRow:
    id: str
    wording: str
    measured: str
    threshold: str
    passed: bool | None
    detail: dict = field(default_factory=dict)


@dataclass
class G2Verdict:
    rules: list[RuleRow]
    pivot: RuleRow
    outcome: str  # GO | PIVOT | STOP | UNMAPPED (a combination the pre-registration does not map; the user decides)
    outcome_reason: str
    n_pass_2to5: int
    dsr_record: dict
    variants: list[dict]
    descriptive: dict
    provenance: dict
    mostly_definition: str = rep.MOSTLY_NOTE


def _row(rid: str, measured: str, threshold: str, passed, **detail) -> RuleRow:
    return RuleRow(rid, rep.WORDING[rid], measured, threshold, None if passed is None else bool(passed), detail)


def sr_variance_of_record(diffs: dict[str, np.ndarray], log_path: Path) -> tuple[float, float, float, str]:
    """(variance used, var of the variants' differential Sharpes, pooled per-trade-R trial variance, source).
    The LARGER finite term is used; there is no fallback (NaN when neither exists)."""
    srs = [s for s in (stats.sharpe(d) for d in diffs.values() if len(d) >= 4) if math.isfinite(s)]
    a = float(np.var(srs, ddof=1)) if len(srs) >= 2 else math.nan
    pooled = [stats.sharpe(t["returns"]) for t in trials.iter_trials("p2_5/rule_only", log_path=log_path, strict=True) if t.get("returns")]
    pooled = [s for s in pooled if math.isfinite(s)]
    b = float(np.var(pooled, ddof=1)) if len(pooled) >= 2 else math.nan
    fin = [x for x in (a, b) if math.isfinite(x)]
    v = max(fin) if fin else math.nan
    return v, a, b, ("variant_differentials" if fin and v == a else "pooled_trials" if fin else "none")


def _premise(res: Path) -> tuple[RuleRow, bool | None]:
    files = sorted((res / "p2_7").glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no premise results under {res / 'p2_7'}")
    vs = [_rj(f)["verdict"] for f in files]
    heads = [h for v in vs for h in v["rule1"]["heads"]]
    dsrs = [h["dsr"] for h in heads]
    ok = all(v["rule1_pass"] for v in vs)
    signs = [h.get("era_same_sign") for h in heads]
    same = None if any(s is None for s in signs) else all(signs)
    n = max(h["n_trials"] for h in heads)
    meas = ("min head DSR " + (rep._f(min(dsrs)) if all(d is not None for d in dsrs) else "n/a") + f" over {len(heads)} head(s), N={n}; "
            "every head must pass")
    return _row("rule1", meas, f"DSR >= {1 - bl.ALPHA} for every head", ok, heads=heads, files=[f.name for f in files]), same


def aggregate(run_dir, *, log_path=None) -> G2Verdict:
    rd = Path(run_dir)
    res = rd / "results"
    info = _rj(res / "run_info.json")
    if not info.get("complete"):
        raise RuntimeError("Gate 2 run is not complete (results/run_info.json): aggregate only the full, final run")
    log = Path(log_path) if log_path else Path(info["log_path"])  # the log run_all actually wrote (d-1eb3 (1))
    if not log.exists() or trials.count_trials(log_path=log, strict=True) != info.get("n_trials"):
        raise RuntimeError(f"trial log {log} missing or its trial count != run_info n_trials {info.get('n_trials')}: "
                           "the DSR of record needs N = every trial of THIS run")
    man = _rj(rd / "manifest.json")
    names = list(man["variants"])
    S = {v: _rj(res / "p2_5" / v / "summary.json") for v in names}
    Z = {v: np.load(res / "p2_5" / v / "diff.npz") for v in names}
    diffs, teff = {v: Z[v]["diff"] for v in names}, {v: float(Z[v]["t_eff"]) for v in names}
    n_trials = trials.count_trials(log_path=log, strict=True)  # FINAL N: every trial in the log
    var, var_a, var_b, src = sr_variance_of_record(diffs, log)
    rec = []
    for v in names:
        d = bl.differential_dsr(diffs[v], n_trials, var, teff[v] if math.isfinite(teff[v]) else None) \
            if math.isfinite(var) and len(diffs[v]) >= 4 else None  # never a fallback variance
        fw, e, vd = S[v]["fold_wins"]["random_entry"], S[v]["era"], S[v]["verdict"]
        r2 = bool(fw["n_valid"] > 0 and fw["frac"] is not None and fw["frac"] >= bl.FOLD_WIN_THRESHOLD and d is not None and d.passes)
        rec.append({"variant": v, "n_pairs": len(diffs[v]), "t_eff": d.t_eff if d else None, "sr": d.sr if d else None,
                    "sr0": d.sr0 if d else None, "dsr": d.dsr if d else None, "dsr_pass": bool(d and d.passes),
                    "dsr_inrun": (S[v]["dsr_inrun"] or {}).get("dsr"), "wins": fw["wins"], "n_valid": fw["n_valid"],
                    "frac": fw["frac"], "rule2": r2, "r3_p": vd["rule3"]["spa_p_consistent"], "rule3": bool(vd["rule3"]["pass"]),
                    "era_pre": e["random_entry"]["pre"]["diff_R"], "era_post": e["random_entry"]["post"]["diff_R"],
                    "same_sign_random": e["random_entry"]["same_sign"], "same_sign_zone": e["placebo_zone"]["same_sign"]})
    p = next(x for x in rec if x["variant"] == PRIMARY)
    r1, r1_same = _premise(res)
    frac = p["frac"]
    r2 = _row("rule2", f"folds {p['wins']}/{p['n_valid']} won ({rep._f(frac)}); DSR {rep._f(p['dsr'])} (N={n_trials}, T_eff "
              f"{rep._f(p['t_eff'])}, SR0 {rep._f(p['sr0'])}, SR var {rep._f(var)} from {src}) [primary variant {PRIMARY}]",
              f"fold-win >= {bl.FOLD_WIN_THRESHOLD} (>= {bl.MIN_FOLD_TRADES} trades/fold) AND DSR >= {1 - bl.ALPHA}", p["rule2"])
    r3 = _row("rule3", f"SPA p {rep._f(p['r3_p'])} vs placebo zones (mean diff {rep._f(S[PRIMARY]['verdict']['rule3']['mean_diff_R'])} R) "
              f"[primary variant]", f"SPA p < {bl.ALPHA} and mean diff > 0", p["rule3"])
    frames = {v: pl.read_parquet(rd / v / "labeled_all.parquet") for v in names}
    pbo = bl.pbo_variants(frames, expected_n=len(names))
    r4 = _row("rule4", f"PBO {rep._f(pbo.pbo)} over {pbo.n_variants} variants, {pbo.n_weeks} weekly bins", f"PBO < {bl.PBO_THRESHOLD}", pbo.passes)
    eff = {"rule1": r1_same if r1.passed else "n/a", "rule2": p["same_sign_random"] if r2.passed else "n/a",
           "rule3": p["same_sign_zone"] if r3.passed else "n/a"}
    judged = {k: s for k, s in eff.items() if s != "n/a"}
    r5 = _row("rule5", "no passing rule among 1-3 to judge" if not judged else
              "; ".join(f"{k}: {'same sign' if s else 'sign flips' if s is False else 'undetermined'}" for k, s in judged.items()),
              "effect (not raw SMC mean) has the same sign pre / from 2013-01-01 for every passing rule among 1-3",
              bool(judged) and all(s is True for s in judged.values()), judged=judged)
    tv = _rj(res / "p2_6" / "time_vol.json")
    bk, dr = any(r["survives"] for r in tv["buckets"]), any(r["survives"] for r in tv["directional"])
    best = max((r for r in tv["buckets"] if r.get("ratio_exec") is not None), key=lambda r: r["ratio_exec"], default=None)
    pivot = _row("pivot", f"buckets surviving: {sum(bool(r['survives']) for r in tv['buckets'])}/{len(tv['buckets'])} "
                 f"(best ratio {rep._f(best['ratio_exec']) if best else 'n/a'}); directional surviving: "
                 f"{sum(bool(r['survives']) for r in tv['directional'])}/{len(tv['directional'])}",
                 "mean|move| >= 1.5x exec cost, BH q < 0.05, AND directional test net of exec costs > 0 (q < 0.05)", bk and dr,
                 buckets_survive=bk, directional_survives=dr)
    rules = [r1, r2, r3, r4, r5]
    n25 = sum(bool(r.passed) for r in rules[1:])
    if r1.passed and r2.passed and n25 >= MOSTLY_MIN:
        out, why = "GO", f"rule 1 passes, rule 2 passes and {n25} of rules 2-5 pass (>= {MOSTLY_MIN}, rule 2 required)."
    elif not r1.passed and pivot.passed:
        out, why = "PIVOT", "rule 1 fails but the time/volatility pivot test survives costs."
    elif not any(r.passed for r in [*rules, pivot]):
        out, why = "STOP", "no rule and not the pivot test passes."
    else:
        out, why = "UNMAPPED", (f"rule 1 {'passes' if r1.passed else 'fails'}, rule 2 {'passes' if r2.passed else 'fails'}, rules 2-5 passing {n25}, pivot "
                                f"{'passes' if pivot.passed else 'fails'}: not covered by GO/PIVOT/STOP (d-d3c6, d-bfa3, d-e7e2); user decision.")
    dsr_rec = {"n_trials": n_trials, "var_variants": var_a, "var_pooled": var_b, "sr_variance": var, "source": src}
    heads = [h for h in r1.detail["heads"] if h.get("sr0") is not None and h.get("n_weeks")]
    mde = {f"rule 1 head {h['head']}": f"min detectable weekly Sharpe (80% power, normal approx.) {rep._f(rep.mde_sr(h['sr0'], h['n_weeks']))} "
           f"vs SR0 {rep._f(h['sr0'])}, {h['n_weeks']} weekly bins" for h in heads}
    if p["sr0"] is not None:
        sd = float(np.std(diffs[PRIMARY], ddof=1))
        m = rep.mde_sr(p["sr0"], p["t_eff"])
        mde["rule 2"] = (f"min detectable per-trade differential Sharpe {rep._f(m)} (= {rep._f(m * sd)} R/trade at SD {rep._f(sd)}) vs SR0 "
                         f"{rep._f(p['sr0'])}, T_eff {rep._f(p['t_eff'])}")
    return G2Verdict(rules, pivot, out, why, n25, dsr_rec, rec, rep.descriptives(frames, man, mde), rep.provenance(rd, man, log))
