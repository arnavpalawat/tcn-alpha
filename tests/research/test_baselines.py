"""P2.5 baselines harness: SYNTHETIC bars and candidates only (no real data, no data/ reads)."""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from tcn_alpha.research import baselines as bl

UTC = dt.timezone.utc
M5 = dt.timedelta(minutes=5)
PIP = 1e-4


from tcn_alpha.labels.setups import SetupParams

SETUP = SetupParams(killzones=tuple(bl.KILLZONES)).as_dict()  # the synthetic candidates also sit in asia


class FixedCosts:
    """Fake cost model: adverse slippage per kind (price units), no commission."""

    def __init__(self, market=0.2 * PIP, stop=0.2 * PIP, limit=0.0):
        self.k = {"market": market, "stop": stop, "limit": limit}

    def slippage(self, ts, side, kind):
        return self.k[kind]

    def commission(self, units):
        return 0.0


def to_bars(opens, highs, lows, closes, start, spread=0.0):
    """Mid OHLC arrays -> bid/ask M5 bars (bar i spans [start + i*5m, start + (i+1)*5m))."""
    n = len(opens)
    h = spread / 2
    cols = {"ts_open": [start + i * M5 for i in range(n)], "ts_close": [start + (i + 1) * M5 for i in range(n)]}
    for side, sgn in (("bid", -1), ("ask", 1)):
        for k, arr in zip("ohlc", (opens, highs, lows, closes)):
            cols[f"{side}_{k}"] = [float(v) + sgn * h for v in arr]
    return pl.DataFrame(cols).with_columns(pl.col("ts_open", "ts_close").dt.cast_time_unit("us").dt.replace_time_zone("UTC"))


def flat_bars(n, start=dt.datetime(2015, 3, 2, 8, 0, tzinfo=UTC), px=1.1):
    a = np.full(n, px)
    return to_bars(a, a, a, a, start)


def cand(bars, dec, cid, d=1, sl=-10, tp=10, extra=None):
    """Candidate decided on bar `dec` (known_at = its close); sl/tp in pips from the flat price."""
    ref = (bars["bid_c"][dec] + bars["ask_c"][dec]) / 2
    return {"candidate_id": cid, "known_at": bars["ts_close"][dec], "tf": "M5", "direction": d, "entry_ref": ref,
            "sl": ref - d * abs(sl) * PIP,
            "tp": ref + d * abs(tp) * PIP, "warmup": False, **(extra or {})}


def make_world(seed, n_days=60, n_cand=80, drift=0.0, horizon=24, sl_pips=8, tp_pips=16, spread=0.8, drift_bars=None, s3_gap=6):
    """Contiguous M5 random-walk market (open == previous close), killzone candidates and, with drift > 0,
    a planted edge: `drift` pips per bar in the candidate's direction for `drift_bars` (default horizon) bars
    after its decision bar."""
    rng = np.random.default_rng(seed)
    start = dt.datetime(2015, 1, 5, tzinfo=UTC)
    n = n_days * 288
    closes_ts = pl.Series([start + (i + 1) * M5 for i in range(n)], dtype=pl.Datetime("us", "UTC"))
    kz = bl.killzone_labels(closes_ts).to_numpy()
    elig = np.flatnonzero((kz != "none") & (np.arange(n) >= 300) & (np.arange(n) < n - horizon - 5))
    picked: list[int] = []
    for i in rng.permutation(elig):
        if len(picked) < n_cand and all(abs(i - j) >= 3 * horizon for j in picked):
            picked.append(int(i))
    dec = np.array(sorted(picked))
    dirs = rng.choice([-1, 1], size=len(dec))
    rets = rng.normal(0, 1.5 * PIP, n)
    for i, d in zip(dec, dirs):
        rets[i + 1 : i + 1 + (drift_bars or horizon)] += d * drift * PIP
    c = 1.1 + np.cumsum(rets)
    o = np.concatenate([[1.1], c[:-1]])
    h = np.maximum(o, c) + np.abs(rng.normal(0, 0.5 * PIP, n))
    l = np.minimum(o, c) - np.abs(rng.normal(0, 0.5 * PIP, n))
    bars = to_bars(o, h, l, c, start, spread * PIP)
    rows = []
    for j, (i, d) in enumerate(zip(dec, dirs)):
        r = cand(bars, int(i), f"c{j:04d}", int(d), sl_pips, tp_pips, extra={"killzone": str(kz[i])})
        p3 = c[i - s3_gap]
        gap = rng.uniform(1, 8) * PIP  # varied zone distance from price
        near = p3 - gap if d == 1 else p3 + gap
        r.update(s3_at=bars["ts_close"][int(i) - s3_gap], zone_top=near if d == 1 else near + 4 * PIP,
                 zone_bottom=near - 4 * PIP if d == 1 else near)
        rows.append(r)
    return bars, frame(rows)


def frame(rows):
    return pl.DataFrame(rows).with_columns(pl.col("known_at").dt.cast_time_unit("us"))


# ---- killzones and exclusions -------------------------------------------------------------------
def test_killzone_labels_follow_ny_clock_across_dst():
    ts = pl.Series([dt.datetime(2015, 1, 6, 7, 0, tzinfo=UTC),    # 02:00 NY winter -> london
                    dt.datetime(2015, 7, 7, 6, 0, tzinfo=UTC),    # 02:00 NY summer -> london
                    dt.datetime(2015, 7, 7, 7, 0, tzinfo=UTC),    # 03:00 NY -> london
                    dt.datetime(2015, 7, 7, 17, 0, tzinfo=UTC),   # 13:00 NY -> none
                    dt.datetime(2015, 7, 7, 18, 0, tzinfo=UTC)],  # 14:00 NY -> ny_pm
                   dtype=pl.Datetime("us", "UTC"))
    assert bl.killzone_labels(ts).to_list() == ["london", "london", "london", "none", "ny_pm"]


def test_excludes_censored_warmup_and_entry_beyond_barrier():
    bars = flat_bars(10)
    rows = [
        cand(bars, 0, "ok"),
        cand(bars, 0, "warm", extra={"warmup": True}),
        cand(bars, 8, "cens"),  # vertical barrier (horizon 5) lies beyond the data
        {**cand(bars, 0, "gap"), "entry_ref": 1.0995, "tp": 1.1000},  # ask open already at TP
        {**cand(bars, 9, "late")},  # no entry bar at all -> null t0/t1
    ]
    lab = bl.label_set(frame(rows), bars, None, bl.BaselineConfig(horizon=5, k_draws=1))
    usable, counts = bl.split_usable(lab)
    assert usable["candidate_id"].to_list() == ["ok"]
    assert counts == {"warmup": 1, "null_t0_t1": 1, "censored": 1, "entry_beyond_barrier": 1}


# ---- label vs engine ----------------------------------------------------------------------------
def test_label_and_engine_agree_on_synthetic_candidates():
    bars, cands = make_world(3, n_days=30, n_cand=40)
    cfg = bl.BaselineConfig(horizon=24)
    lab = bl.label_set(cands, bars, None, cfg, FixedCosts())
    rep = bl.check_label_engine(lab, bars, None, cfg, FixedCosts())
    assert rep.ok and rep.n_barrier > 5 and rep.n_time > 0  # both exit kinds were actually compared
    assert rep.max_abs_dR_barrier < 1e-6 and rep.max_abs_dR_time < 1e-6


def test_consistency_check_catches_drift():
    bars, cands = make_world(3, n_days=30, n_cand=20)
    cfg = bl.BaselineConfig(horizon=24)
    lab = bl.label_set(cands, bars, None, cfg, FixedCosts())
    tampered = lab.with_columns(pl.when(pl.col("candidate_id") == "c0000").then(pl.col("ret_R") + 0.5)
                                .otherwise(pl.col("ret_R")).alias("ret_R"))
    with pytest.raises(AssertionError, match="drift"):
        bl.check_label_engine(tampered, bars, None, cfg, FixedCosts())
    with pytest.raises(AssertionError, match="drift"):  # engine and label priced with different costs
        bl.check_label_engine(lab, bars, None, cfg, FixedCosts(market=1.0 * PIP))


# ---- matched random entries ---------------------------------------------------------------------
def dec_idx(bars, known):
    pos = {t: i for i, t in enumerate(bars["ts_close"].to_list())}
    return np.array([pos[t] for t in known.to_list()])


def test_random_entries_preserve_direction_distances_session_and_month():
    bars, cands = make_world(5, n_days=60, n_cand=50)
    cfg = bl.BaselineConfig(horizon=24, k_draws=4, seed=11, exclude_bars=12)
    pl_ = bl.matched_random_entries(cands, bars, cfg, session_features=None)
    assert pl_.height == cands.height * 4
    real = {r["candidate_id"]: r for r in cands.iter_rows(named=True)}
    kz = bl.killzone_labels(pl_["known_at"]).to_list()
    for r, z in zip(pl_.iter_rows(named=True), kz):
        o = real[r["real_id"]]
        assert r["direction"] == o["direction"] and r["tf"] == o["tf"]
        assert abs(abs(r["entry_ref"] - r["sl"]) - abs(o["entry_ref"] - o["sl"])) < 1e-12
        assert abs(abs(r["tp"] - r["entry_ref"]) - abs(o["tp"] - o["entry_ref"])) < 1e-12
        assert (r["tp"] - r["entry_ref"]) * r["direction"] > 0 > (r["sl"] - r["entry_ref"]) * r["direction"]
        assert z == r["killzone"] == o["killzone"]  # same session / killzone
        assert (r["known_at"].year, r["known_at"].month) == (o["known_at"].year, o["known_at"].month)


def test_random_entries_avoid_real_candidates_and_are_deterministic():
    bars, cands = make_world(5, n_days=60, n_cand=50)
    cfg = bl.BaselineConfig(horizon=24, k_draws=6, seed=11, exclude_bars=12)
    a, b = bl.matched_random_entries(cands, bars, cfg, session_features=None), bl.matched_random_entries(cands, bars, cfg, session_features=None)
    assert a.equals(b)
    assert not a.equals(bl.matched_random_entries(cands, bars, bl.BaselineConfig(horizon=24, k_draws=6, seed=12), session_features=None))
    real_i, plc_i = dec_idx(bars, cands["known_at"]), dec_idx(bars, a["known_at"])
    assert np.abs(plc_i[:, None] - real_i[None, :]).min() > cfg.exclude_bars
    assert plc_i.max() + cfg.horizon <= bars.height - 1  # the whole horizon is visible


# ---- placebo zones ------------------------------------------------------------------------------
def test_placebo_zones_keep_context_height_distances_and_s4_rule():
    bars, cands = make_world(7, n_days=60, n_cand=50)
    cfg = bl.BaselineConfig(horizon=24, k_draws=8, seed=3, w2_bars=24)
    z = bl.placebo_zone_entries(cands, bars, cfg, session_features=None)
    assert 0 < z.height <= cands.height * 8
    real = {r["candidate_id"]: r for r in cands.iter_rows(named=True)}
    pos = {t: i for i, t in enumerate(bars["ts_close"].to_list())}
    allowed = set(bl.killzone_labels(cands["known_at"]).to_list())
    for r in z.iter_rows(named=True):
        o = real[r["real_id"]]
        assert r["direction"] == o["direction"] and r["s3_at"] == o["s3_at"]  # same setup context and timing
        assert abs((r["zone_top"] - r["zone_bottom"]) - (o["zone_top"] - o["zone_bottom"])) < 1e-12  # height
        assert abs(abs(r["entry_ref"] - r["sl"]) - abs(o["entry_ref"] - o["sl"])) < 1e-12
        assert abs(abs(r["tp"] - r["entry_ref"]) - abs(o["tp"] - o["entry_ref"])) < 1e-12
        j, i3 = pos[r["known_at"]], pos[r["s3_at"]]
        assert 1 <= j - i3 <= cfg.w2_bars and r["killzone"] in allowed
        b = bars.row(j, named=True)  # S4 rule on the executable side, close not through the far edge
        mid = (b["bid_c"] + b["ask_c"]) / 2
        if r["direction"] == 1:
            assert b["ask_l"] <= r["zone_top"] and mid >= r["zone_bottom"]
        else:
            assert b["bid_h"] >= r["zone_bottom"] and mid <= r["zone_top"]
    again = bl.placebo_zone_entries(cands, bars, cfg, session_features=None)
    assert z.equals(again) and not z.equals(bl.placebo_zone_entries(cands, bars, bl.BaselineConfig(horizon=24, k_draws=8, seed=4), session_features=None))


# ---- planted edge / no edge ---------------------------------------------------------------------
def run_world(tmp_path, seed, drift, *, k=40, name="t.jsonl", horizon=24, **kw):
    bars, cands = make_world(seed, n_days=90, n_cand=120, drift=drift, horizon=horizon, **kw)
    cfg = bl.BaselineConfig(horizon=horizon, k_draws=k, seed=1, n_boot=400, test_span=dt.timedelta(days=30))
    return bl.run_baselines(cands, bars, None, cfg, FixedCosts(), session_features=None, log_path=tmp_path / name)


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    """Edge tied to the entry bar itself: a short burst right after the decision bar, S3 well before it."""
    return run_world(tmp_path_factory.mktemp("planted"), seed=21, drift=2.0, drift_bars=3, horizon=6, s3_gap=20)


@pytest.fixture(scope="module")
def context_edge(tmp_path_factory):
    """Edge carried by the setup context (drift over the whole horizon starting at S3+gap): placebo zones share it."""
    return run_world(tmp_path_factory.mktemp("context"), seed=21, drift=0.4)


@pytest.fixture(scope="module")
def noedge(tmp_path_factory):
    return run_world(tmp_path_factory.mktemp("noedge"), seed=21, drift=0.0)


def test_planted_edge_ranks_real_above_every_placebo(planted):
    assert planted.real["mean_R"] > 0.2 and planted.consistency.ok
    for arm in bl.ARMS:
        a = planted.arms[arm]
        assert a.percentile["mean_R"] >= 95 and a.p_value["mean_R"] <= 0.05, (arm, a.p_value)
        assert a.spa.p_consistent < 0.05 and a.mean_diff_R > 0.2, (arm, a.spa)
    assert planted.spa_flat.p_consistent < 0.05


def test_context_edge_beats_random_entries_but_not_placebo_zones(context_edge):
    """The zone arm isolates the zone: an edge that lives in the setup context is shared by zone placebos."""
    rnd, zone = context_edge.arms["random_entry"], context_edge.arms["placebo_zone"]
    assert rnd.percentile["mean_R"] >= 99 and rnd.spa.p_consistent < 0.05
    assert zone.p_value["mean_R"] > 0.05


def test_no_edge_real_is_not_significantly_better(noedge):
    assert noedge.real["mean_R"] < 0.1
    for arm in bl.ARMS:
        a = noedge.arms[arm]
        assert a.p_value["mean_R"] > 0.05 and a.spa.p_consistent > 0.05, (arm, a.p_value, a.spa)
    assert noedge.spa_flat.p_consistent > 0.05  # costs make "always flat" at least as good


# ---- trial log and folds ------------------------------------------------------------------------
def test_every_configuration_reaches_the_trial_log(tmp_path):
    from tcn_alpha.validation import trials

    bars, cands = make_world(9, n_days=40, n_cand=40)
    log = tmp_path / "trials.jsonl"
    for horizon, k in ((24, 5), (12, 5), (24, 7)):
        cfg = bl.BaselineConfig(horizon=horizon, k_draws=k, n_boot=50, test_span=dt.timedelta(days=15))
        bl.run_baselines(cands, bars, None, cfg, FixedCosts(), session_features=None, setup_params=SETUP, log_path=log)
    recs = trials.read_trials(log_path=log)
    assert trials.count_trials(log_path=log) == 3  # 3 configurations, one trial each; arms are not trials
    assert sorted({r["experiment"] for r in recs}) == ["p2_5/rule_only"]
    keys = {(r["experiment"], r["params"]["horizon"], r["params"]["k_draws"]) for r in recs}
    assert len(keys) == 3 and all(r["params"]["setup"] == SETUP and r["folds"] for r in recs)
    assert all(len(r["returns"]) > 0 for r in recs)


def test_per_fold_table_covers_only_usable_rows():
    bars, cands = make_world(9, n_days=60, n_cand=60)
    cands = cands.with_columns(pl.when(pl.col("candidate_id") < "c0010").then(True).otherwise(False).alias("warmup"))
    cfg = bl.BaselineConfig(horizon=24, k_draws=3, n_boot=50, test_span=dt.timedelta(days=20))
    lab = bl.label_set(cands, bars, None, cfg, FixedCosts())
    usable, counts = bl.split_usable(lab)
    assert counts["warmup"] == 10
    folds = bl.fold_table(usable, {}, cfg)
    assert folds["n"].sum() == usable.height and folds.height >= 2
    assert (folds["test_start"].diff().drop_nulls() == dt.timedelta(days=20)).all()


# ---- report -------------------------------------------------------------------------------------
def test_report_renders_every_section_on_synthetic_results(planted, tmp_path):
    md = bl.write_report(planted, tmp_path / "r" / "report.md").read_text()
    for h in ("## Configuration", "## Net-of-cost metrics", "## Real vs placebo draws", "## SPA (Hansen)",
              "## Placebo coverage", "## Per fold", "real vs always-flat", "entry_beyond_barrier"):
        assert h in md
    assert "| real (rule-only SMC) | 120 |" in md and "nan" not in md.lower().replace("nan%", "")
    assert md.count("\n|") > 40 and "Label vs engine consistency: OK" in md


def test_cli_parser_only_no_data_access():
    """The real-data entry point is parsed here, never executed."""
    a = bl.build_parser().parse_args(["--candidates", "c.parquet", "--horizon", "24", "--k-draws", "50"])
    assert (a.horizon, a.k_draws, a.w2, a.end) == (24, 50, None, "2022-01-01")


def test_placebo_zone_touches_wait_in_blackout_and_rollover():
    bars, cands = make_world(7, n_days=60, n_cand=50)
    cfg = bl.BaselineConfig(horizon=24, k_draws=8, seed=3)
    n = bars.height
    closes = bars["ts_close"]
    rollover = (np.arange(n) % 3 == 0).astype(int)
    blackout = (np.arange(n) % 5 == 1).astype(int)
    feats = pl.DataFrame({"ts_close": closes, "sess_in_rollover": rollover, "sess_news_in_blackout": blackout})
    pos = {t: i for i, t in enumerate(closes.to_list())}
    free = bl.placebo_zone_entries(cands, bars, cfg, session_features=None)
    gated = bl.placebo_zone_entries(cands, bars, cfg, session_features=feats)
    ids = np.array([pos[t] for t in gated["known_at"].to_list()])
    assert gated.height > 0 and not (rollover[ids] | blackout[ids]).any()
    assert any((rollover | blackout)[pos[t]] for t in free["known_at"].to_list())  # ungated arm is not denied
    only_news = bl.placebo_zone_entries(cands, bars, bl.BaselineConfig(horizon=24, k_draws=8, seed=3, block_rollover=False),
                                        session_features=feats)
    ids = np.array([pos[t] for t in only_news["known_at"].to_list()])
    assert not blackout[ids].any() and rollover[ids].any()
    with pytest.raises(ValueError, match="cover every bar"):
        bl.placebo_zone_entries(cands, bars, cfg, session_features=feats.head(10))


def test_session_gate_features_come_from_the_sessions_detector():
    bars, _ = make_world(7, n_days=3, n_cand=2)
    mids = [((pl.col(f"bid_{k}") + pl.col(f"ask_{k}")) / 2).alias(f"mid_{k}") for k in "ohlc"]
    f = bl.session_gate_features(bars.with_columns(mids), "M5")  # real bars carry mid_* columns
    assert f.height == bars.height and set(f["sess_in_rollover"].unique()) == {0, 1}


def test_time_exit_matches_engine_across_an_open_close_gap():
    mids = [1.1000] * 4 + [1.1003] * 4  # bar 4 opens 3 pips above bar 3's close
    a = np.array(mids)
    bars = to_bars(a, a, a, a, dt.datetime(2015, 3, 2, 8, 0, tzinfo=UTC))
    cfg = bl.BaselineConfig(horizon=3)
    lab = bl.label_set(frame([cand(bars, 0, "g", sl=-20, tp=40)]), bars, None, cfg, FixedCosts())
    assert bl.check_label_engine(lab, bars, None, cfg, FixedCosts()).ok  # default tolerance 1e-6
