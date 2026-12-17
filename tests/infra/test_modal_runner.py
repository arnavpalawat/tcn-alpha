import datetime as dt
import sys
import types

import pytest

from tcn_alpha.infra import modal_runner as mr
from tcn_alpha.validation import trials
from tcn_alpha.validation.cv import Fold

UTC = dt.timezone.utc


def _folds(n=3):
    t = dt.datetime(2020, 1, 1, tzinfo=UTC)
    return [Fold(i, [0, 1], [2], t + dt.timedelta(days=7 * i), t + dt.timedelta(days=7 * (i + 1))) for i in range(n)]


@pytest.fixture
def toy(monkeypatch):
    mod = types.ModuleType("toyjobs")

    def ok(params, data):
        return {"metrics": {"score": params["a"] * 10 + data.fold.index + data.seed * 0.001}, "returns": [0.1, -0.1]}

    def flaky(params, data):
        if data.fold.index == 1:
            raise RuntimeError("boom")
        return {"metrics": {"score": float("nan")}}

    mod.ok, mod.flaky = ok, flaky
    monkeypatch.setitem(sys.modules, "toyjobs", mod)


def test_local_three_folds_logged(toy, tmp_path):
    log = tmp_path / "t.jsonl"
    jobs = mr.make_jobs("toyjobs:ok", {"a": 1}, _folds(), [7])
    out = mr.run_jobs(jobs, "local", experiment="e", log_path=log)
    assert [o["status"] for o in out] == ["ok"] * 3
    recs = trials.read_trials("e", log_path=log)
    assert [r["folds"] for r in recs] == [[0], [1], [2]]
    assert recs[0]["params"]["seed"] == 7 and recs[0]["returns"] == [0.1, -0.1]


def test_failed_job_is_logged_with_error_status(toy, tmp_path):
    log = tmp_path / "t.jsonl"
    jobs = mr.make_jobs("toyjobs:flaky", {}, _folds(), [1])
    out = mr.run_jobs(jobs, "local", experiment="e", log_path=log)
    assert [o["status"] for o in out] == ["ok", "error", "ok"]
    recs = trials.read_trials(log_path=log)
    assert len(recs) == 3  # failures count toward N
    assert recs[1]["metrics"]["status"] == "error" and "boom" in recs[1]["metrics"]["error"]
    assert recs[0]["metrics"]["score"] is None  # NaN sanitised so the log line is valid


def test_bad_fn_path_and_holdout_purpose_refused():
    f = mr.FoldSpec.from_fold(_folds(1)[0])
    with pytest.raises(ValueError):
        mr.JobSpec("not a path", {}, f, 0)
    with pytest.raises(PermissionError):
        mr.JobSpec("a.b:c", {}, f, 0, purpose="holdout")


def test_sealed_fold_window_refused():
    t = dt.datetime(2024, 1, 1, tzinfo=UTC)
    with pytest.raises(PermissionError):
        mr.make_jobs("a.b:c", {}, [Fold(0, [], [], t, t + dt.timedelta(days=7))], [0])


def test_determinism_and_pool(tmp_path):
    jobs = mr.make_jobs("tcn_alpha.infra.modal_runner:echo_job", {}, _folds(), [3, 4])
    a = mr.run_jobs(jobs, "local", experiment="e", log_path=tmp_path / "a.jsonl")
    b = mr.run_jobs(jobs, "local", experiment="e", log_path=tmp_path / "b.jsonl")
    p = mr.run_jobs(jobs, "local", experiment="e", log_path=tmp_path / "p.jsonl", max_parallel=2)
    assert a == b == p
    assert a[0]["result"] != a[1]["result"]  # different seeds differ


def _bars(path, times):
    import polars as pl

    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"ts_close": times}).with_columns(pl.col("ts_close").dt.replace_time_zone("UTC")).write_parquet(path)
    return path


def test_extract_excludes_sealed_and_verifies(tmp_path):
    from tcn_alpha.data import bars

    src = tmp_path / "src"
    for y, ts in ((2023, dt.datetime(2023, 6, 1)), (2024, dt.datetime(2024, 6, 1))):
        _bars(bars.bars_path(src, "EUR_USD", "M5", y), [ts])
    files = mr.build_extract(tmp_path / "out", instrument="EUR_USD", tfs=["M5"],
                             start=dt.datetime(2023, 1, 1, tzinfo=UTC), root=src)
    assert [p.stem for p in files] == ["2023"]
    mr.assert_extract_clean(files)


def test_upload_with_sealed_timestamps_refused(tmp_path):
    bad = _bars(tmp_path / "2024.parquet", [dt.datetime(2023, 12, 31), dt.datetime(2024, 1, 1)])
    with pytest.raises(PermissionError, match="sealed"):
        mr.assert_extract_clean([bad])
    other = tmp_path / ".env"
    other.write_text("OANDA_API_TOKEN=x")
    with pytest.raises(PermissionError):
        mr.assert_extract_clean([other])


def test_budget_guard():
    ok = mr.RunPlan("modal", 10, 0.5, 1.5, 30.0)
    assert mr.check_budget(ok) is ok  # 7.5 <= 30
    with pytest.raises(mr.BudgetExceeded):
        mr.check_budget(mr.RunPlan("modal", 100, 1.0, 1.5, 30.0))  # 150 > 30
    with pytest.raises(mr.BudgetExceeded):
        mr.check_budget(mr.RunPlan("modal", 1, 1.0, 1.5, None))
