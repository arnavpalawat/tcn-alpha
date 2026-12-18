"""Pre-registered rule statistics of the P2.5 baselines (d-d3c6 / d-0c31): synthetic data only."""

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_baselines as tb  # noqa: E402
from tcn_alpha.labels.setups import SetupParams  # noqa: E402
from tcn_alpha.research import baselines as bl  # noqa: E402
from tcn_alpha.validation import trials  # noqa: E402

UTC = dt.timezone.utc


def folds_frame(rows):
    return pl.DataFrame(rows, schema={"fold": pl.Int64, "test_start": pl.Datetime("us", "UTC"), "n": pl.Int64,
                                      "mean_R": pl.Float64, "random_entry_mean_R": pl.Float64}, orient="row")


def test_fold_wins_drops_thin_folds_and_undefined_arms():
    d = lambda y: dt.datetime(y, 6, 1, tzinfo=UTC)
    f = folds_frame([(0, d(2011), 10, 0.2, 0.0), (1, d(2012), 4, 9.0, 0.0), (2, d(2014), 5, -0.1, 0.0),
                     (3, d(2015), 9, 0.3, float("nan")), (4, d(2016), 8, 0.1, 0.0)])
    wins, n, frac = bl.fold_wins(f, "random_entry")
    assert (wins, n, frac) == (2, 3, 2 / 3)  # fold 1 (n<5) and fold 3 (no placebo) do not count
    assert bl.fold_wins(f.head(0), "random_entry")[1] == 0


def test_era_split_same_sign_and_cut():
    d = lambda y: dt.datetime(y, 1, 1, tzinfo=UTC)
    f = folds_frame([(0, d(2012), 10, 0.2, 0.0), (1, dt.datetime(2012, 12, 31, 23, tzinfo=UTC), 10, 0.4, 0.0),
                     (2, d(2013), 10, 0.1, 0.0), (3, d(2014), 10, 0.3, 0.0)])
    e = bl.era_split(f, "random_entry")
    assert e["pre"]["n_folds"] == 2 and e["post"]["n_folds"] == 2 and e["same_sign"] is True
    assert e["pre"]["diff_R"] == pytest.approx(0.3) and e["post"]["diff_R"] == pytest.approx(0.2)
    flip = folds_frame([(0, d(2012), 10, 0.2, 0.0), (1, d(2014), 10, -0.2, 0.0)])
    assert bl.era_split(flip, "random_entry")["same_sign"] is False
    assert bl.era_split(flip.head(1), "random_entry")["same_sign"] is None


def test_effective_n_shrinks_with_overlap_and_dsr_uses_it():
    t = dt.datetime(2015, 1, 5, tzinfo=UTC)
    m = dt.timedelta(minutes=5)
    grid = [t + i * m for i in range(100)]
    same = bl.effective_n([grid[0]] * 4, [grid[9]] * 4, grid)
    apart = bl.effective_n([grid[0], grid[10], grid[20], grid[30]], [grid[9], grid[19], grid[29], grid[39]], grid)
    assert same == pytest.approx(1.0) and apart == pytest.approx(4.0)
    x = np.random.default_rng(0).normal(0.1, 1.0, 400)
    full, thin = bl.differential_dsr(x, 10, 0.001, 400), bl.differential_dsr(x, 10, 0.001, 40)
    assert thin.dsr < full.dsr and thin.t_eff == 40
    assert bl.differential_dsr(x, 100, 0.001, 400).dsr < full.dsr  # more trials, harder bar
    assert np.isnan(bl.differential_dsr(x[:2], 1, 0.0).dsr)


def variant_frame(seed, n=300, mu=0.0):
    rng = np.random.default_rng(seed)
    t0 = [dt.datetime(2015, 1, 5, tzinfo=UTC) + dt.timedelta(hours=53 * i) for i in range(n)]
    return pl.DataFrame({"candidate_id": [f"c{i}" for i in range(n)], "t0": t0,
                         "t1": [x + dt.timedelta(hours=1) for x in t0],
                         "ret_R": rng.normal(mu, 1.0, n), "censored": [False] * n, "exit_reason": ["tp"] * n},
                        schema_overrides={"t0": pl.Datetime("us", "UTC"), "t1": pl.Datetime("us", "UTC")})


def test_pbo_variants_matrix_and_report(tmp_path):
    vs = {k: variant_frame(i) for i, k in enumerate(bl.PREREGISTERED_VARIANTS)}
    rep = bl.pbo_variants(vs, n_blocks=8)
    assert rep.matrix.shape[1] == 5 and rep.n_variants == 5 and rep.n_weeks == rep.matrix.shape[0]
    assert all(w.weekday() == 0 for w in rep.weeks)  # UTC Monday bins
    assert rep.matrix.sum() == pytest.approx(sum(v["ret_R"].sum() for v in vs.values()))
    assert 0.0 <= rep.pbo <= 1.0
    md = bl.render_pbo(rep)
    assert "Rule 4" in md and ("PASS" in md or "FAIL" in md) and md.count("\n20") >= rep.n_weeks
    with pytest.raises(ValueError, match="expected 5"):
        bl.pbo_variants({"a": vs["default_htf_on"], "b": vs["default_htf_off"]})
    log = tmp_path / "t.jsonl"
    bl.pbo_variants(vs, n_blocks=8, log_path=log, log_variants=True)
    assert trials.count_trials(log_path=log) == 5


def test_split_usable_counts_entry_beyond_barrier_before_censored():
    n = 4
    df = pl.DataFrame({"t0": [dt.datetime(2015, 1, 5, tzinfo=UTC)] * n, "t1": [dt.datetime(2015, 1, 5, tzinfo=UTC)] * n,
                       "ret_R": [0.1, 0.2, 0.3, None], "censored": [False, True, False, True],
                       "exit_reason": ["weekend", "entry_beyond_barrier", "tp", "censored_data_end"]})
    usable, c = bl.split_usable(df)
    assert c == {"warmup": 0, "null_t0_t1": 0, "entry_beyond_barrier": 1, "censored": 1}
    assert usable["exit_reason"].to_list() == ["weekend", "tp"]


def test_weekend_rows_are_skipped_not_compared():
    bars, cands = tb.make_world(3, n_days=30, n_cand=20)
    cfg = bl.BaselineConfig(horizon=24)
    lab = tb.bl.label_set(cands, bars, None, cfg, tb.FixedCosts())
    tampered = lab.with_columns(pl.when(pl.col("candidate_id") == "c0000").then(pl.lit("weekend"))
                                .otherwise(pl.col("exit_reason")).alias("exit_reason"),
                                pl.when(pl.col("candidate_id") == "c0000").then(pl.col("ret_R") + 5)
                                .otherwise(pl.col("ret_R")).alias("ret_R"))
    rep = bl.check_label_engine(tampered, bars, None, cfg, tb.FixedCosts())
    assert rep.ok and rep.n_weekend_skipped == 1


def test_random_entries_respect_session_gates():
    bars, cands = tb.make_world(7, n_days=60, n_cand=50)
    cfg = bl.BaselineConfig(horizon=24, k_draws=6, seed=3)
    n = bars.height
    blackout = (np.arange(n) % 4 == 1).astype(int)
    feats = pl.DataFrame({"ts_close": bars["ts_close"], "sess_in_rollover": np.zeros(n, dtype=int),
                          "sess_news_in_blackout": blackout})
    g = bl.matched_random_entries(cands, bars, cfg, session_features=feats)
    pos = {t: i for i, t in enumerate(bars["ts_close"].to_list())}
    assert g.height > 0 and not any(blackout[pos[t]] for t in g["known_at"].to_list())
    free = bl.matched_random_entries(cands, bars, cfg, session_features=None)
    assert any(blackout[pos[t]] for t in free["known_at"].to_list())


def test_draw_chunks_reproduce_the_full_generation():
    bars, cands = tb.make_world(7, n_days=40, n_cand=30)
    cfg = bl.BaselineConfig(horizon=24, k_draws=7, seed=3)
    for gen in (lambda d: bl.matched_random_entries(cands, bars, cfg, session_features=None, draws=d),
                lambda d: bl.placebo_zone_entries(cands, bars, cfg, session_features=None, draws=d)):
        parts = pl.concat([gen(range(0, 3)), gen(range(3, 7))])
        key = ["real_id", "draw"]
        assert parts.sort(key).equals(gen(None).sort(key))


def test_setup_agreement_is_enforced():
    setup = SetupParams().as_dict()
    cfg = bl.BaselineConfig.from_setup(setup, 24)
    assert (cfg.w2_bars, cfg.allowed_killzones) == (setup["W2"], tuple(setup["killzones"]))
    bl.check_setup_agreement(cfg, setup)
    for bad in (bl.BaselineConfig(horizon=24, w2_bars=setup["W2"] + 1), bl.BaselineConfig(horizon=24, block_news=False),
                bl.BaselineConfig(horizon=24, allowed_killzones=("london",))):
        with pytest.raises(ValueError, match="disagrees"):
            bl.check_setup_agreement(bad, setup)
    with pytest.raises(ValueError, match="taken from"):
        bl.BaselineConfig.from_setup(setup, 24, w2_bars=5)
    bars, cands = tb.make_world(9, n_days=20, n_cand=10)
    off = cands.with_columns(pl.lit("asia").alias("killzone"))
    with pytest.raises(ValueError, match="outside"):
        bl.check_setup_agreement(cfg, setup, off)


def test_run_baselines_verdict_and_report(tmp_path):
    bars, cands = tb.make_world(21, n_days=90, n_cand=120, drift=2.0, drift_bars=3, horizon=6, s3_gap=20)
    cfg = bl.BaselineConfig(horizon=6, k_draws=30, seed=1, n_boot=200, test_span=dt.timedelta(days=30))
    log = tmp_path / "t.jsonl"
    res = bl.run_baselines(cands, bars, None, cfg, tb.FixedCosts(), session_features=None, log_path=log,
                           variant="v", draw_chunk=7)
    assert trials.count_trials(log_path=log) == 1  # the variant only; arms are comparisons
    v = res.verdict
    assert set(v) == {"rule2", "rule3", "rule4", "rule5"} and v["rule4"]["pass"] is None
    assert v["rule2"]["n_trials"] == 1 and v["rule2"]["fold_wins"]["threshold"] == 0.6
    assert v["rule2"]["t_eff"] <= v["rule2"]["n_pairs"]
    assert v["rule2"]["pass"] is True and v["rule3"]["pass"] is True
    # the aggregator recomputes the rule-2 DSR of record from the exposed inputs (final N, conservative variance)
    assert res.diff is not None and res.diff.size == res.dsr.n and res.t_eff == pytest.approx(res.dsr.t_eff)
    again = bl.differential_dsr(res.diff, res.dsr.n_trials, float("nan"), res.t_eff)
    assert again.dsr == pytest.approx(res.dsr.dsr) and again.sr == pytest.approx(res.dsr.sr)
    md = bl.render_report(res)
    for line in ("Rule 2 (", "Rule 3 (", "Rule 4 (", "Rule 5 ("):
        assert line in md
    assert "**PASS**" in md and "NOT RUN" in md
    rep = bl.pbo_variants({k: variant_frame(i) for i, k in enumerate(bl.PREREGISTERED_VARIANTS)}, n_blocks=8)
    md2 = bl.render_report(res, pbo=rep)
    assert "NOT RUN" not in md2.split("Rule 4 (")[1].split("\n")[0] and res.verdict["rule4"]["pbo"] == pytest.approx(rep.pbo)
    chunk_all = bl.run_baselines(cands, bars, None, cfg, tb.FixedCosts(), session_features=None,
                                 log_path=tmp_path / "u.jsonl", draw_chunk=1000)
    assert chunk_all.arms["random_entry"].pooled == res.arms["random_entry"].pooled  # chunking never changes results
