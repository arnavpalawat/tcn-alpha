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
