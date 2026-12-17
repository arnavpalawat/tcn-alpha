"""Gate 1 evidence suite: run_suite, feature-name uniqueness, T4 over all events, real-data-style T1 spot-check
(must catch a leaky detector), sanity tables, and the CLI end to end on a synthetic data dir (no real data, no holdout)."""

import datetime as dt
import json

import polars as pl
import pytest

from tcn_alpha.smc import suite
from tcn_alpha.smc.core import Detector, Step
from tcn_alpha.smc.suite import DETECTORS, run_suite
from tcn_alpha.smc.testing import random_bars

T0 = dt.datetime(2010, 3, 2, 0, 5, tzinfo=dt.timezone.utc)  # Tuesday, a development year
BARS = random_bars(900, seed=3, start=T0)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("TCN_ALPHA_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("TCN_ALPHA_ROOT", str(tmp_path / "root"))


@pytest.fixture(scope="module")
def res():
    return run_suite(BARS, "M5")


def test_registry_covers_every_detector_on_main():
    assert {"sessions", "registry", "swings", "displacement", "fvg", "structure", "dealing_range", "equal_levels", "sweep"} <= set(DETECTORS)
    assert all(callable(f) for f in DETECTORS.values())


def test_run_suite_shapes_and_detector_column(res):
    assert res.features.height == BARS.height and res.features["ts_close"].to_list() == BARS["ts_close"].to_list()
    assert set(res.events["detector"].unique()) <= set(DETECTORS) and res.events.height > 100
    assert set(res.seconds) == set(DETECTORS) and "detector" in res.state_updates.columns
    assert res.events["event_id"].n_unique() == res.events.height


def test_feature_columns_unique_and_shared_columns_identical(res):
    assert len(set(res.features.columns)) == len(res.features.columns)
    solo = run_suite(BARS, "M5", ["displacement"]).features
    assert res.features.select(solo.columns).equals(solo)  # structure's embedded disp_* columns did not change the values


def test_feature_collision_with_different_values_is_refused():
    a = pl.DataFrame({"ts_close": [1, 2], "x": [1.0, 2.0]})
    assert suite._join_features([a, pl.DataFrame({"ts_close": [1, 2], "x": [1.0, 2.0], "y": [0, 1]})]).columns == ["ts_close", "x", "y"]
    with pytest.raises(AssertionError, match="different values"):
        suite._join_features([a, pl.DataFrame({"ts_close": [1, 2], "x": [1.0, 3.0]})])


def test_t4_over_all_events_and_catches_violation(res):
    assert suite.check_t4_events(res.events, res.state_updates) == res.events.height
    bad = res.events.head(1).with_columns(anchor_at=pl.col("known_at") + pl.duration(minutes=5))
    with pytest.raises(AssertionError, match="T4"):
        suite.check_t4_events(bad)
    orphan = res.state_updates.head(1).with_columns(event_id=pl.lit("nope"))
    with pytest.raises(AssertionError, match="unknown event"):
        suite.check_t4_events(res.events, orphan)


class Leaky(Detector):
    """Deliberately peeks at the NEXT bar of the full series; the last bar of a truncated run cannot."""

    name = "leaky"

    def __init__(self, full: pl.DataFrame) -> None:
        super().__init__("M5")
        self.c, self.i = full["mid_c"].to_list(), -1

    def _step(self, bar):
        self.i += 1
        return Step(features={"next_c": self.c[self.i + 1] if self.i + 1 < len(self.c) else 0.0})


def test_t1_truncation_catches_leaky_and_passes_causal():
    msg = suite.t1_truncation(lambda bars: Leaky(bars), BARS, k=10)
    assert msg is not None and "T1 violated" in msg and "features" in msg
    assert suite.t1_truncation(lambda: DETECTORS["swings"]("M5"), BARS, k=4) is None
    out = suite.t1_spot_check(BARS.head(300), "M5", ["fvg", "sweep"], k=2)
    assert set(out) == {"fvg", "sweep"} and all(v["ok"] for v in out.values())


def test_rates_and_nan_tables(res):
    rows = suite.event_rates(res.events, BARS)
    assert {r["detector"] for r in rows} == set(res.events["detector"].unique())
    assert all(r["total"] > 0 and 0 < r["top_hour_share"] <= 1 for r in rows)
    assert any(r["label"] == "bos/int" for r in rows)
    n_days = BARS["ts_close"].dt.date().n_unique()
    sw = suite.sweep_class_rates(res.events, res.state_updates, n_days)
    assert sw and all(k.count("/") == 1 for k in sw)
    nr = suite.nan_rates(res.features)
    assert "ts_close" not in nr and all(0 <= v <= 1 for v in nr.values())
    assert suite.nan_rates(pl.DataFrame({"ts_close": [1, 2], "a": [float("nan"), 1.0], "b": [None, None]}, schema_overrides={"b": pl.Float64})) == {"b": 1.0, "a": 0.5}


def test_chart_windows_one_per_detector_family(res):
    wins = suite.chart_windows(res.events, BARS, n=50, half=60)
    assert {d for d, *_ in wins} == set(res.events["detector"].unique())
    lo, hi = BARS["ts_close"].min(), BARS["ts_close"].max()
    assert all(lo <= t0 < t1 <= hi for _, _, t0, t1 in wins)
    assert len(suite.chart_windows(res.events, BARS, n=3)) == 3


def _write_bars(tmp_path):
    p = tmp_path / "data" / "bars" / "oanda" / "EUR_USD" / "M5" / "2010.parquet"
    p.parent.mkdir(parents=True)
    BARS.write_parquet(p)


def test_cli_end_to_end_on_synthetic_parquet(tmp_path):
    _write_bars(tmp_path)
    out = tmp_path / "run"
    rc = suite.main(["--tf", "M5", "--start", "2010-03-02", "--end", "2010-03-06", "--charts", "4", "--t1-cuts", "2", "--out", str(out)])
    assert rc == 0
    for f in ("events", "state_updates", "features"):
        assert pl.read_parquet(out / f"{f}.parquet").height > 0
    s = json.loads((out / "summary.json").read_text())
    assert s["bars"] > 0 and s["t4_events_checked"] > 0 and all(v["ok"] for v in s["t1_spot_check"].values())
    assert len(s["charts"]) == 4 and all((out / "charts" / p.rsplit("/", 1)[1]).exists() for p in s["charts"])


def test_cli_default_out_is_under_data_dir_and_dev_only(tmp_path):
    _write_bars(tmp_path)
    suite.main(["--tf", "M5", "--start", "2010-03-02", "--end", "2010-03-04", "--charts", "0", "--t1-cuts", "0"])
    assert list((tmp_path / "data" / "derived" / "detectors").glob("EUR_USD_M5_*/summary.json"))
    for start, end in (("2022-03-02", "2022-03-04"), ("2030-01-01", "2030-01-02")):
        with pytest.raises(SystemExit, match="development split"):
            suite.main(["--tf", "M5", "--start", start, "--end", end])
    with pytest.raises(SystemExit, match="no bars"):
        suite.main(["--tf", "M5", "--start", "2011-03-02", "--end", "2011-03-04"])
