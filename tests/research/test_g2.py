"""Gate 2 runner + aggregator on SYNTHETIC module outputs in tmp dirs (scratch logs only; no real data, no real log)."""

import datetime as dt
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from tcn_alpha.research import baselines as bl
from tcn_alpha.research import detector_experiments as de
from tcn_alpha.research import g2, g2_adapters as ad, pipeline
from tcn_alpha.research import premise as pm
from tcn_alpha.validation import trials

UTC = dt.timezone.utc
NAMES = list(pipeline.VARIANTS)
WEEK0 = dt.datetime(2012, 8, 6, tzinfo=UTC)  # Monday; 60 weekly bins cross 2013-01-01
EFFECT = dict(r1=True, r2=True, r3=True, r4=True, pivot=(True, True), era_random=True, era_zone=True, era_r1=True)


def _labeled(v: int, overfit: bool) -> pl.DataFrame:
    rows, rng = [], np.random.default_rng(v)
    for w in range(60):  # persistent ranking (low PBO) or a ranking that reverses in the second half (PBO ~ 1)
        r = 0.3 * v * (-1 if overfit and w >= 30 else 1) + rng.normal()
        t1 = WEEK0 + dt.timedelta(weeks=w, days=2)
        rows.append({"candidate_id": f"c{v}_{w}", "known_at": t1 - dt.timedelta(hours=2), "t0": t1 - dt.timedelta(hours=1), "t1": t1,
                     "ret_R": r, "exit_reason": "tp", "censored": False, "warmup": False})
    return pl.DataFrame(rows).with_columns(pl.col(c).cast(pl.Datetime("us", "UTC")) for c in ("known_at", "t0", "t1"))


def make_run(tmp_path, *, r1=True, r2=True, r3=True, r4=True, pivot=(True, True), era_random=True, era_zone=True,
             era_r1=True, complete=True, diff_len=400):
    rd = tmp_path / "run"
    res = rd / "results"
    (res / "p2_6").mkdir(parents=True)
    (res / "p2_7").mkdir()
    (rd / "manifest.json").write_text(json.dumps({"run_id": "synthetic", "git_sha": "abc", "tf": "M5", "label": {"horizon": 48},
                                                  "variants": {v: {} for v in NAMES}}))
    rng = np.random.default_rng(1)
    log = rd / g2.LOG_NAME
    for i, v in enumerate(NAMES):
        (rd / v).mkdir()
        _labeled(i + 1, overfit=not r4).write_parquet(rd / v / "labeled_all.parquet")
        d = res / "p2_5" / v
        d.mkdir(parents=True)
        mu = (0.5 if r2 else 0.0) + 0.01 * i
        np.savez(d / "diff.npz", diff=rng.normal(mu, 1.0, diff_len), t_eff=float(diff_len))
        era = lambda same: {"pre": {"diff_R": 0.1}, "post": {"diff_R": 0.1 if same else -0.1}, "same_sign": same}  # noqa: E731
        (d / "summary.json").write_text(json.dumps({
            "verdict": {"rule3": {"pass": r3, "spa_p_consistent": 0.01 if r3 else 0.5, "mean_diff_R": 0.1}},
            "fold_wins": {"random_entry": {"wins": 7 if r2 else 3, "n_valid": 10, "frac": 0.7 if r2 else 0.3}},
            "era": {"random_entry": era(era_random), "placebo_zone": era(era_zone)}, "dsr_inrun": {"dsr": 0.5}}))
        trials.log_trial("p2_5/rule_only", {"variant": v}, returns=list(rng.normal(0.005 * i, 1.0, 3000)), log_path=log, code_version="t")
    for i in range(30):
        trials.log_trial("filler", {"i": i}, log_path=log, code_version="t")
    head = {"head": "logit", "dsr": 0.99 if r1 else 0.2, "n_trials": 35, "n_weeks": 600, "sr0": 0.1, "era_same_sign": era_r1}
    (res / "p2_7" / "default.json").write_text(json.dumps({"verdict": {"rule1_pass": r1, "rule1": {"heads": [head]}}}))
    row = lambda s: {"bucket": "kz_ny_am", "survives": s, "ratio_exec": 2.0 if s else 0.5}  # noqa: E731
    (res / "p2_6" / "time_vol.json").write_text(json.dumps({"buckets": [row(pivot[0])], "directional": [row(pivot[1])]}))
    (res / "run_info.json").write_text(json.dumps({"complete": complete, "log_path": str(log),
                                                   "n_trials": trials.count_trials(log_path=log, strict=True)}))
    return rd


def rules(v):
    return {r.id: r.passed for r in v.rules}


def test_go(tmp_path):
    v = g2.aggregate(make_run(tmp_path))
    assert v.outcome == "GO" and all(rules(v).values()) and v.n_pass_2to5 == 4
    assert v.dsr_record["n_trials"] == 35  # 5 rule_only + 30 filler: N from the final log


def test_go_with_three_of_four(tmp_path):
    v = g2.aggregate(make_run(tmp_path, r4=False))  # PBO overfit -> rule 4 fails; 2, 3, 5 pass
    assert rules(v)["rule4"] is False and v.n_pass_2to5 == 3 and v.outcome == "GO"


def test_pivot(tmp_path):
    v = g2.aggregate(make_run(tmp_path, r1=False, r2=False, r3=False, r4=False))
    assert rules(v)["rule1"] is False and v.pivot.passed is True and v.outcome == "PIVOT"


def test_stop(tmp_path):
    v = g2.aggregate(make_run(tmp_path, r1=False, r2=False, r3=False, r4=False, pivot=(False, False)))
    assert not any(rules(v).values()) and v.outcome == "STOP"


def test_unmapped_when_rule1_passes_but_not_mostly(tmp_path):
    v = g2.aggregate(make_run(tmp_path, r3=False, r4=False))  # rules 2 and 5 pass only: 2 of 4
    assert v.n_pass_2to5 == 2 and v.outcome == "UNMAPPED"


def test_unmapped_when_only_a_later_rule_passes(tmp_path):
    v = g2.aggregate(make_run(tmp_path, r1=False, r2=False, r3=True, r4=False, pivot=(False, False)))
    assert rules(v)["rule3"] is True and v.outcome == "UNMAPPED"


def test_pivot_needs_buckets_and_directional(tmp_path):
    assert g2.aggregate(make_run(tmp_path, r1=False, pivot=(True, False))).pivot.passed is False


def test_rule5_judges_only_passing_rules(tmp_path):
    # rule 2 fails with a sign flip (ignored), rule 3 passes with a stable sign, rule 1 fails
    v = g2.aggregate(make_run(tmp_path, r1=False, r2=False, r3=True, era_random=False, era_zone=True))
    assert rules(v)["rule5"] is True and v.rules[4].detail["judged"] == {"rule3": True}


def test_rule5_fails_on_sign_flip_of_a_passing_rule(tmp_path):
    v = g2.aggregate(make_run(tmp_path, era_random=False))  # rule 2 passes but its effect flips sign
    assert rules(v)["rule2"] is True and rules(v)["rule5"] is False
    assert g2.aggregate(make_run(tmp_path / "b", era_r1=None)).rules[4].passed is False  # undetermined era is not a pass


def test_rule5_not_satisfiable_when_nothing_passes(tmp_path):
    v = g2.aggregate(make_run(tmp_path, r1=False, r2=False, r3=False))
    assert v.rules[4].passed is False and v.rules[4].detail["judged"] == {}


def test_sr_variance_takes_the_larger_term(tmp_path):
    rng, log = np.random.default_rng(0), tmp_path / "l.jsonl"
    spread = {f"v{i}": rng.normal(0.15 * i, 1.0, 400) for i in range(5)}  # variants' Sharpes far apart
    for _ in range(5):  # pooled trials nearly identical Sharpe
        trials.log_trial("p2_5/rule_only", {}, returns=list(rng.normal(0.1, 1.0, 5000)), log_path=log, code_version="t")
    v, a, b, src = g2.sr_variance_of_record(spread, log)
    assert src == "variant_differentials" and v == a > b
    flat = {f"v{i}": np.tile([1.0, -1.0, 2.0, 0.0], 100) for i in range(5)}  # identical Sharpes: variance 0
    log2 = tmp_path / "l2.jsonl"
    for i in range(3):
        trials.log_trial("p2_5/rule_only", {}, returns=list(rng.normal(0.2 * i, 1.0, 200)), log_path=log2, code_version="t")
    v, a, b, src = g2.sr_variance_of_record(flat, log2)
    assert src == "pooled_trials" and v == b > a


def test_no_variance_means_no_dsr_and_rule2_fails(tmp_path):
    assert np.isnan(g2.sr_variance_of_record({"v": np.zeros(2)}, tmp_path / "none.jsonl")[0])
    v = g2.aggregate(make_run(tmp_path, diff_len=3))  # too few pairs for any DSR: never a fallback variance
    assert rules(v)["rule2"] is False and v.variants[0]["dsr"] is None


def test_aggregate_refuses_incomplete_run(tmp_path):
    with pytest.raises(RuntimeError, match="not complete"):
        g2.aggregate(make_run(tmp_path, complete=False))


def test_descriptives_overlap_and_era(tmp_path):
    ds = g2.aggregate(make_run(tmp_path)).descriptive
    x = ds["variants"]["default"]
    assert x["usable"] == 60 and x["era_trades"] == {"pre": 21, "post": 39} and x["share_overlapping"] == 0.0
    assert x["share_takeable_one_position"] == 1.0 and "rule 2" in ds["mde"]
    from tcn_alpha.research.g2_report import overlap_stats
    t = dt.datetime(2020, 1, 1, tzinfo=UTC)
    h = dt.timedelta(hours=1)
    ov = pl.DataFrame({"t0": [t, t + h / 2, t + 3 * h], "t1": [t + h, t + 2 * h, t + 4 * h]})
    assert overlap_stats(ov) == {"n": 3, "share_overlapping": 2 / 3, "share_takeable_one_position": 2 / 3}


def test_render_has_every_rule_and_decision(tmp_path):
    md = g2.render(g2.aggregate(make_run(tmp_path)))
    for k in ("(1) PREMISE P2.7", "(2) P2.5: rule-only", "(3) P2.5: SMC zones", "(4) PBO < 0.5", "(5) Same sign", "PIVOT TEST",
              "d-d3c6", "d-0c31", "d-df29", "d-1eb3", "Gate 2 verdict: GO", "UNMAPPED", "synthetic", "manifest sha256",
              "g2_trials.jsonl (35 lines)"):
        assert k in md, k


def _manifest(rd, variants=None):
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "manifest.json").write_text(json.dumps({"variants": {v: {} for v in (variants or NAMES)},
                                                  "years": list(g2.DEV_YEARS)}))


def test_run_all_refuses_stale_results(tmp_path):
    rd = tmp_path / "r"
    _manifest(rd)
    (rd / "results" / "p2_7").mkdir(parents=True)
    (rd / "results" / "p2_7" / "default.json").write_text("{}")  # e.g. left over from a rehearsal
    with pytest.raises(FileExistsError, match="not empty"):
        g2.run_all(rd)


def test_run_all_refuses_non_dev_years(tmp_path):
    rd = tmp_path / "r"
    rd.mkdir()
    (rd / "manifest.json").write_text(json.dumps({"variants": {v: {} for v in NAMES}, "years": [2010, 2011]}))
    with pytest.raises(ValueError, match="development years"):
        g2.run_all(rd)


def test_aggregate_refuses_log_that_does_not_match_the_run(tmp_path):
    rd = make_run(tmp_path)
    trials.log_trial("extra", {}, log_path=rd / g2.LOG_NAME, code_version="t")  # N drifts from run_info
    with pytest.raises(RuntimeError, match="trial count"):
        g2.aggregate(rd)
    info = json.loads((rd / "results" / "run_info.json").read_text())
    (rd / "results" / "run_info.json").write_text(json.dumps({**info, "log_path": str(tmp_path / "missing.jsonl")}))
    with pytest.raises(RuntimeError, match="missing"):
        g2.aggregate(rd)


def test_run_all_refuses_existing_log(tmp_path):
    rd = tmp_path / "r"
    _manifest(rd)
    (rd / g2.LOG_NAME).write_text("")
    with pytest.raises(FileExistsError):
        g2.run_all(rd)


def test_run_all_refuses_log_outside_run_dir_and_bad_inputs(tmp_path):
    rd = tmp_path / "r"
    _manifest(rd)
    with pytest.raises(ValueError, match="under the run dir"):
        g2.run_all(rd, log_path=tmp_path / "elsewhere.jsonl")
    with pytest.raises(ValueError, match="permutation"):
        g2.run_all(rd, order=("p2_6", "p2_7"))
    _manifest(tmp_path / "r2", ["default"])
    with pytest.raises(ValueError, match="pre-registered"):
        g2.run_all(tmp_path / "r2")


def test_run_all_orders_steps_and_marks_complete(tmp_path, monkeypatch):
    rd, seen = tmp_path / "r", []
    _manifest(rd)

    def step(name):
        def f(ctx):
            seen.append(name)
            trials.log_trial(name, {}, log_path=ctx.log_path, code_version="t")
        return f

    for n in ("p2_6", "p2_7", "p2_5"):
        monkeypatch.setitem(g2._STEPS, n, step(n))
    log = g2.run_all(rd, order=("p2_5", "p2_6", "p2_7"))
    info = json.loads((rd / "results" / "run_info.json").read_text())
    assert seen == ["p2_5", "p2_6", "p2_7"] and info["complete"] and info["n_trials"] == 3 and log == rd / g2.LOG_NAME
    with pytest.raises(FileExistsError):  # a second run can never reuse the log of record
        g2.run_all(rd)


def test_failed_step_leaves_run_incomplete(tmp_path, monkeypatch):
    rd = tmp_path / "r"
    _manifest(rd)
    monkeypatch.setitem(g2._STEPS, "p2_6", lambda ctx: None)
    monkeypatch.setitem(g2._STEPS, "p2_7", lambda ctx: None)
    monkeypatch.setitem(g2._STEPS, "p2_5", lambda ctx: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        g2.run_all(rd)
    info = json.loads((rd / "results" / "run_info.json").read_text())
    assert info["complete"] is False and info["done"] == ["p2_6"]


def test_go_requires_rule_2(tmp_path):
    v = g2.aggregate(make_run(tmp_path, r2=False))  # rule 1, 3, 4, 5 pass: 3 of rules 2-5, but rule 2 (required) fails
    assert rules(v)["rule2"] is False and v.n_pass_2to5 == 3 and v.outcome == "UNMAPPED" and "rule 2 fails" in v.outcome_reason


def test_default_order_and_premise_prior_trials_wiring(tmp_path, monkeypatch):
    assert g2.ORDER == ("p2_6", "p2_5", "p2_7")
    rd, seen = tmp_path / "r", {}
    _manifest(rd)
    for n, k in (("p2_6", 2), ("p2_5", 3), ("p2_7", 0)):
        def f(ctx, n=n, k=k):
            seen[n] = trials.count_trials(log_path=ctx.log_path)  # trials in the log when the step starts
            for i in range(k):
                trials.log_trial(n, {"i": i}, log_path=ctx.log_path, code_version="t")
        monkeypatch.setitem(g2._STEPS, n, f)
    g2.run_all(rd)
    assert seen == {"p2_6": 0, "p2_5": 2, "p2_7": 5}  # premise starts after 5 trials: its prior_trials


# ---- adapters: the REAL module functions on tiny synthetic inputs (tmp logs, no real data) ----------------------
sys.path.insert(0, str(Path(__file__).parent))
import test_baselines as TB  # noqa: E402
import test_detector_experiments as TD  # noqa: E402
import test_premise as TP  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("TCN_ALPHA_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("TCN_ALPHA_ROOT", str(tmp_path / "root"))


def _ctx(tmp_path, tf, **kw):
    rd = tmp_path / "run"
    rd.mkdir(exist_ok=True)
    return ad.Ctx(rd, {"tf": tf, "label": {"horizon": 24}, "variants": {}}, rd / g2.LOG_NAME, **kw)


def test_adapter_p27_runs_premise_with_prior_trials_and_aggregator_reads_it(tmp_path):
    bars, feats, cands = TP.make_market(seed=0, beta=0.5)
    ev = pl.DataFrame({"event_id": [f"z{i}" for i in range(300, 9000, 150)], "type": "fvg", "direction": 1}).with_columns(
        known_at=bars["ts_close"].gather(list(range(300, 9000, 150))), top=bars["mid_c"].gather(list(range(300, 9000, 150))) - 3e-4,
        bottom=bars["mid_c"].gather(list(range(300, 9000, 150))) - 5e-4)
    cfg = pm.PremiseConfig(n_placebo=6, n_boot=200, min_train=100, heads=("logit", "ridge"))
    ctx = _ctx(tmp_path, "H1", premise_config=cfg, cache={"data": (bars, None), "suite": SimpleNamespace(features=feats, events=ev)})
    (ctx.run_dir / "default").mkdir()
    cands.write_parquet(ctx.run_dir / "default" / "labeled_all.parquet")
    for i in range(7):
        trials.log_trial("earlier", {"i": i}, log_path=ctx.log_path, code_version="t")
    ad.p27(ctx)
    out = json.loads((ctx.run_dir / "results" / "p2_7" / "default.json").read_text())
    r1 = out["verdict"]["rule1"]
    assert r1["prior_trials"] == 7 and r1["n_trials"] == 7 + r1["n_trials_run"] and [h["head"] for h in r1["heads"]] == ["logit", "ridge"]
    assert out["zones"] is not None and trials.count_trials(log_path=ctx.log_path) == 7 + r1["n_trials_run"]
    row, _ = g2._premise(ctx.run_dir / "results")
    assert row.id == "rule1" and isinstance(row.passed, bool)


def test_adapter_p26_runs_detector_experiments_and_pivot_test(tmp_path):
    bars = TD.bars_from_closes(TD.disp_path(12_000, cont_pips=1.0, seed=31), wick=0.00005, start=dt.datetime(2015, 1, 5, 0, 5, tzinfo=UTC))
    cost = SimpleNamespace(round_trip_pips=lambda ts: 0.6)
    ctx = _ctx(tmp_path, "M5", n_boot=50, cache={"data": (bars, None), "costs": cost})
    ad.p26(ctx)
    out = ctx.run_dir / "results" / "p2_6"
    tv = json.loads((out / "time_vol.json").read_text())
    assert tv["buckets"] and tv["directional"] and all("survives" in r and "q" in r for r in tv["buckets"] + tv["directional"])
    assert (out / "round_numbers.md").exists() and (out / "time_vol.md").exists()
    exps = {t["experiment"] for t in trials.iter_trials(log_path=ctx.log_path)}
    assert "p2_6_time_vol" in exps and "p2_6_round_numbers" in exps


def test_adapter_p25_runs_baselines_for_every_variant(tmp_path):
    bars, cands = TB.make_world(3, n_days=40, n_cand=40, drift=0.0, horizon=24)
    bars = bars.with_columns(**{f"mid_{k}": (pl.col(f"bid_{k}") + pl.col(f"ask_{k}")) / 2 for k in "ohlc"})  # the loaders' schema
    setup = {"W2": 24, "killzones": sorted(cands["killzone"].unique().to_list()), "block_news": True, "block_rollover": True, "pip": 1e-4}
    ctx = _ctx(tmp_path, "M5", k_draws=6, cache={"data": (bars, None), "costs": TB.FixedCosts()})
    ctx.manifest["variants"] = {v: {"setup_params": setup} for v in NAMES}
    for v in NAMES:
        (ctx.run_dir / v).mkdir()
        cands.write_parquet(ctx.run_dir / v / "candidates_all.parquet")
    ad.p25(ctx)
    for v in NAMES:
        d = ctx.run_dir / "results" / "p2_5" / v
        s = json.loads((d / "summary.json").read_text())
        assert {"random_entry", "placebo_zone"} <= set(s["fold_wins"]) and {"rule3", "rule2"} <= set(s["verdict"]) and (d / "report.md").exists()
        assert {"pre", "post", "same_sign"} <= set(s["era"]["random_entry"])
        z = np.load(d / "diff.npz")
        assert len(z["diff"]) == s["dsr_inrun"]["n"] and z["t_eff"] == pytest.approx(s["dsr_inrun"]["t_eff"])  # the differential behind the DSR
    assert {t["params"]["variant"] for t in trials.iter_trials("p2_5/rule_only", log_path=ctx.log_path)} == set(NAMES)


def test_diff_and_teff_reads_result_and_refuses_without_it():
    d, te = ad.diff_and_teff(SimpleNamespace(diff=[3.0, 4.0, 5.0], t_eff=2.5))
    assert list(d) == [3.0, 4.0, 5.0] and te == 2.5
    with pytest.raises(ValueError, match="cannot be recomputed"):
        ad.diff_and_teff(SimpleNamespace())

