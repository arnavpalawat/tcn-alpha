"""Gate 2 pipeline on synthetic S5 in a tmp data dir laid out like the real one (candles/ + bars/ + spreads/).

Scenario A straddles 2014/2015, scenario B straddles the development end (2021/2022, with 2022 data present on disk
that the pipeline must never read). One hand-built long setup (tests/labels/test_setups.py `long_path`) is planted at
the start of each window; the flat tail after it never touches SL/TP, so the label can only exit on the time barrier.
HTF state is stubbed (as in test_setups) for in-process runs; the process-pool test runs unstubbed (no candidates).
"""

import datetime as dt
import json

import numpy as np
import polars as pl
import pytest

from tcn_alpha.data import bars, candles, splits, spreads
from tcn_alpha.labels.setups import SetupParams, run_inputs as real_run_inputs
from tcn_alpha.research import pipeline

UTC = dt.timezone.utc
PIP = 1e-4
A_START = dt.datetime(2014, 12, 30, 5, 0, tzinfo=UTC)  # Tue 00:00 NY; S4 ~09:45 UTC (London KZ)
B_START = dt.datetime(2021, 12, 29, 5, 0, tzinfo=UTC)  # Wed
TAIL_P = 3.0  # flat tail inside (sl, tp) of the planted candidate


def seg(closes, o, wick=0.5):
    out = []
    for c in closes:
        out.append((o, max(o, c) + wick, min(o, c) - wick, c))
        o = c
    return out


def long_path():
    p = seg([35.5, 34.5] * 10, 35) + seg([33, 31, 29, 27, 25, 23], 34.5) + seg([24, 25, 26, 25, 24], 23)
    p += seg([22, 20, 18, 16, 14, 12], 24) + seg([13, 14, 15, 14, 13], 12) + seg([10, 8, 5, 2], 13)
    p += [(2, 2.5, -4, 1)] + seg([7, 14, 21], 1) + seg([20, 18, 15, 12, 9, 6, 3, 1], 21) + seg([5, 8, 10, TAIL_P], 1)
    return p


def s5_of(path, start, end):
    """S5 candles: the planted M5 path from `start`, then a flat tail at TAIL_P pips up to `end` (in-session only)."""
    n_path, n_all = len(path), int((end - start).total_seconds() // 300)
    ohlc = np.array([[1.1 + x * PIP for x in b] for b in path] + [[1.1 + TAIL_P * PIP] * 4] * (n_all - n_path))
    k = np.arange(60)
    o, h, l, c = (np.repeat(ohlc[:, i], 60) for i in range(4))
    t = np.repeat(np.arange(n_all), 60)
    frac = np.tile(k, n_all) / 60.0
    mo, mc = o + (c - o) * frac, o + (c - o) * (frac + 1 / 60)
    mh, ml = np.maximum(mo, mc), np.minimum(mo, mc)
    mh[np.tile(k, n_all) == 1] = h[np.tile(k, n_all) == 1]
    ml[np.tile(k, n_all) == 2] = l[np.tile(k, n_all) == 2]
    ts = [start + dt.timedelta(seconds=5 * i) for i in range(n_all * 60)]
    half = 0.25 * PIP
    cols = {"ts": ts}
    for side, sgn in (("bid", -1), ("ask", 1)):
        for name, v in zip("ohlc", (mo, mh, ml, mc)):
            cols[f"{side}_{name}"] = v + sgn * half
    df = pl.DataFrame({**cols, "volume": np.ones(n_all * 60, dtype=np.int64)}, schema_overrides={"ts": pl.Datetime("us", "UTC")})
    assert t.size == df.height
    return candles.with_flags(df.filter(~bars.off_session_expr()))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    mp = pytest.MonkeyPatch()
    mp.setenv("TCN_ALPHA_DATA", str(root))
    mp.setenv("TCN_ALPHA_ROOT", str(tmp_path_factory.mktemp("repo")))
    s5 = pl.concat([s5_of(long_path(), A_START, dt.datetime(2015, 1, 9, tzinfo=UTC)),
                    s5_of(long_path(), B_START, dt.datetime(2022, 1, 5, tzinfo=UTC))]).sort("ts")
    for (y, m), g in s5.with_columns(pl.col("ts").dt.year().alias("_y"), pl.col("ts").dt.month().alias("_m")).group_by(["_y", "_m"]):
        path, _ = candles.month_paths(root, "EUR_USD", "S5", y, m)
        path.parent.mkdir(parents=True, exist_ok=True)
        g.drop("_y", "_m").sort("ts").write_parquet(path)
    for y in (2014, 2015, 2021, 2022):
        bars.build_year(root, "EUR_USD", y)
    prof = pl.DataFrame([{"regime": r, "utc_minute": m, "median": 0.8} for r in ("summer", "winter", "mixed") for m in range(1440)])
    pp = spreads.profile_path(root, "EUR_USD", splits.SPLIT.dev_start, splits.SPLIT.dev_end)
    pp.parent.mkdir(parents=True, exist_ok=True)
    prof.write_parquet(pp)
    yield root
    mp.undo()


@pytest.fixture
def stub_htf(monkeypatch):
    def stubbed(b, tf, news_events=None):
        r = real_run_inputs(b, tf, news_events)
        r.features = r.features.with_columns(pl.lit(1).cast(pl.Int64).alias("htf_H1_int_state"))
        return r

    monkeypatch.setattr(pipeline, "run_inputs", stubbed)


H = 576  # 48 h of M5 bars
D = ("default",)


def test_candidate_only_from_its_own_year_and_label_crosses_the_year(world, stub_htf, tmp_path):
    m14 = pipeline.build_year(2014, variants=D, horizon=H, out_dir=tmp_path)["default"]
    c = pl.read_parquet(tmp_path / "default" / "y2014" / "candidates.parquet")
    lab = pl.read_parquet(tmp_path / "default" / "y2014" / "labeled.parquet")
    assert c.height == 1 and m14["counts"]["candidates_generated"] == 1 and c["direction"][0] == 1
    assert dt.datetime(2014, 12, 30, tzinfo=UTC) <= c["known_at"][0] < dt.datetime(2014, 12, 31, tzinfo=UTC)
    assert lab.height == 1 and lab.select(c.columns).equals(c)
    r = lab.row(0, named=True)
    assert r["exit_reason"] == "time" and r["label"] == 0 and not r["censored"]
    assert r["t1"] >= dt.datetime(2015, 1, 1, tzinfo=UTC) > r["known_at"]  # resolved with next year's bars
    # 2015 sees the same candidate in its warm-up context but must not own it
    m15 = pipeline.build_year(2015, variants=D, horizon=H, out_dir=tmp_path)["default"]
    assert m15["counts"]["candidates_generated"] == 1 and m15["counts"]["candidates"] == 0
    assert pl.read_parquet(tmp_path / "default" / "y2015" / "candidates.parquet").height == 0


def test_label_never_reads_past_the_development_end(world, stub_htf, tmp_path):
    m = pipeline.build_year(2021, variants=D, horizon=1000, out_dir=tmp_path, weekend_exit=False)["default"]  # 2022 bars exist on disk; they must not be loaded
    r = pl.read_parquet(tmp_path / "default" / "y2021" / "labeled.parquet").row(0, named=True)
    assert m["counts"]["candidates"] == 1 and r["censored"] and r["exit_reason"] == "censored_data_end"
    assert r["t1"] < splits.SPLIT.dev_end and m["max_t1"] < splits.SPLIT.dev_end.isoformat()
    assert m["label_bars_to"] == splits.SPLIT.dev_end.isoformat()


def test_refuses_non_development_years(world, tmp_path):
    for y in (2022, 2009, 2024):
        with pytest.raises(splits.HoldoutViolation):
            pipeline.build_year(y, variants=D, out_dir=tmp_path)
    with pytest.raises(splits.HoldoutViolation):
        pipeline.build_all([2021, 2022], 1, run_id="x", variants=D)
    assert not (tmp_path / "default" / "y2022").exists()


def test_two_runs_are_byte_identical_and_manifest_matches(world, stub_htf):
    ms = [pipeline.build_all([2014, 2015], 1, run_id=f"det{i}", variants=D, horizon=H) for i in (0, 1)]
    v0, v1 = ms[0]["variants"]["default"], ms[1]["variants"]["default"]
    assert v0["files"] == v1["files"] and v0["trial_key"] == v1["trial_key"]
    assert {y: v["sha256"] for y, v in v0["per_year"].items()} == {y: v["sha256"] for y, v in v1["per_year"].items()}
    d = pipeline.default_out_dir("det0")
    assert pipeline.file_sha256(d / "default" / "labeled_all.parquet") == v0["files"]["labeled_all.parquet"]
    assert pl.read_parquet(d / "default" / "candidates_all.parquet").height == 1 and pl.read_parquet(d / "default" / "labeled_all.parquet").height == 1
    meta = json.loads((d / "default" / "y2014" / "meta.json").read_text())
    assert meta["label"]["horizon"] == H and meta["label"]["weekend_exit"] is True and meta["setup_params"]["warmup_days"] == 45 and meta["git_sha"] and meta["variant"] == "default"


def test_process_pool_builds_years_and_concatenates(world, tmp_path):
    m = pipeline.build_all([2015, 2014], 2, run_id="pool", variants=D, horizon=H)  # unstubbed: HTF warm-up absent -> no candidates
    d = pipeline.default_out_dir("pool")
    assert m["years"] == [2014, 2015] and m["workers"] == 2 and set(m["variants"]["default"]["per_year"]) == {2014, 2015}
    lab = pl.read_parquet(d / "default" / "labeled_all.parquet")
    assert lab.height == 0 and "label" in lab.columns and "candidate_id" in lab.columns
    assert json.loads((d / "manifest.json").read_text())["variants"]["default"]["files"] == m["variants"]["default"]["files"]


def test_registry_is_exactly_the_preregistered_set_and_frozen():
    assert dict(pipeline.VARIANTS) == {
        "default": {}, "rr1": {"min_rr": 1.0}, "nohtf": {"require_htf": False},
        "rr1_nohtf": {"min_rr": 1.0, "require_htf": False}, "wide": {"s1_swing_scales": ("int", "ext"), "require_htf": False}}
    with pytest.raises(TypeError):
        pipeline.VARIANTS["x"] = {}
    with pytest.raises(TypeError):
        pipeline.VARIANTS["rr1"]["min_rr"] = 0.0
    assert pipeline.make_params("rr1").min_rr == 1.0 and pipeline.make_params("default").warmup_days == 45


def test_missing_field_and_unknown_variant_fail_loudly(monkeypatch):
    monkeypatch.setattr(pipeline, "VARIANTS", {"ghost": {"no_such_field": 1}, "default": {}})
    with pytest.raises(ValueError, match=r"no_such_field.*d-d3c6\+d-0c31|d-d3c6\+d-0c31.*no_such_field"):
        pipeline.make_params("ghost")
    with pytest.raises(ValueError, match="no_such_field"):  # build_all fails before creating any year work
        pipeline.build_all([2014], 1, run_id="never", variants=("default", "ghost"))
    with pytest.raises(KeyError, match="unknown variant"):
        pipeline.make_params("nope")
    assert not pipeline.default_out_dir("never").exists() or not any(pipeline.default_out_dir("never").iterdir())


def test_variants_share_one_suite_and_are_isolated(world, stub_htf, monkeypatch):
    calls = []
    inner = pipeline.run_inputs
    monkeypatch.setattr(pipeline, "run_inputs", lambda *a, **k: calls.append(1) or inner(*a, **k))
    monkeypatch.setattr(pipeline, "VARIANTS", {"default": {}, "rr1": {"min_rr": 1.0}, "rr_huge": {"min_rr": 1e6}, "wide2": {"s1_swing_scales": ("int", "ext")}})
    m = pipeline.build_all([2014], 1, run_id="iso", horizon=H)
    assert len(calls) == 1  # one suite per year for 4 variants
    d, v = pipeline.default_out_dir("iso"), m["variants"]
    ids = {k: set(pl.read_parquet(d / k / "candidates_all.parquet")["candidate_id"]) for k in v}
    assert len(ids["default"]) == 1 and ids["rr1"] <= ids["default"] and ids["rr_huge"] == set() <= ids["rr1"]
    assert ids["wide2"] >= ids["default"]  # wider swing scales only admit more sweeps here
    assert v["rr_huge"]["counts"]["blocked"] == 1 and v["default"]["counts"]["blocked"] == 0
    assert v["default"]["trial_key"] != v["rr1"]["trial_key"] and len({x["trial_key"] for x in v.values()}) == 4
    solo = pipeline.build_all([2014], 1, run_id="iso-solo", variants=D, horizon=H)  # sharing the suite changes nothing
    assert solo["variants"]["default"]["per_year"][2014]["sha256"] == v["default"]["per_year"][2014]["sha256"]


def test_manifest_is_complete(world, stub_htf, monkeypatch):
    monkeypatch.setattr(pipeline, "VARIANTS", {"default": {}, "rr1": {"min_rr": 1.0}})
    m = pipeline.build_all([2014, 2015], 1, run_id="man", horizon=H)
    d = pipeline.default_out_dir("man")
    assert json.loads(json.dumps(m)) == json.loads((d / "manifest.json").read_text()) and set(m["variants"]) == {"default", "rr1"}
    for k, v in m["variants"].items():
        assert v["overrides"] == dict(pipeline.VARIANTS[k]) and v["trial_key"] == pipeline.make_params(k).trial_key()
        assert v["setup_params"] == pipeline.make_params(k).as_dict() and set(v["counts"]) >= {"candidates", "labeled", "censored", "blocked"}
        for n, sha in v["files"].items():
            assert pipeline.file_sha256(d / k / n) == sha
        for y, py in v["per_year"].items():  # in-memory keys are ints
            assert set(py["sha256"]) == {"candidates.parquet", "labeled.parquet"}
            assert pipeline.file_sha256(d / k / f"y{y}" / "labeled.parquet") == py["sha256"]["labeled.parquet"]
            assert (d / k / f"y{y}" / "meta.json").exists()


@pytest.mark.skipif(not hasattr(SetupParams, "require_htf") and "require_htf" not in getattr(SetupParams, "__dataclass_fields__", {}),
                    reason="SetupParams.require_htf not landed yet (other team, d-0c31)")
def test_htf_off_variants_build_and_superset_default(world, monkeypatch):  # unstubbed: HTF warm-up absent, so only nohtf can emit
    m = pipeline.build_all([2014], 1, run_id="allfive", horizon=H)
    d = pipeline.default_out_dir("allfive")
    assert set(m["variants"]) == set(pipeline.VARIANTS)
    ids = {k: set(pl.read_parquet(d / k / "candidates_all.parquet")["candidate_id"]) for k in m["variants"]}
    assert ids["default"] <= ids["nohtf"] and ids["rr1"] <= ids["default"] and ids["rr1_nohtf"] <= ids["nohtf"]


def test_parse_years_and_workers():
    assert pipeline.parse_years("2010-2012") == [2010, 2011, 2012] and pipeline.parse_years("2015") == [2015]
    assert 1 <= pipeline.default_workers() <= 12
