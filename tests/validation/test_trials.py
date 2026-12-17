import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tcn_alpha.validation import trials


@pytest.fixture
def log(tmp_path):
    return tmp_path / "trials" / "trials.jsonl"


def test_log_and_read_roundtrip(log):
    rec = trials.log_trial(
        "exp_a", {"lookback": 5, "k": 2.0}, folds=[0, 1], returns=[0.1, -0.2],
        metrics={"sharpe": 0.3}, code_version="abc", log_path=log,
    )
    (got,) = trials.read_trials(log_path=log)
    assert got == rec
    assert got["params"] == {"lookback": 5, "k": 2.0}
    assert got["folds"] == [0, 1] and got["returns"] == [0.1, -0.2]
    assert got["code_version"] == "abc" and got["timestamp"].endswith("+00:00")


def test_count_by_experiment_and_duplicates_count(log):
    for _ in range(3):
        trials.log_trial("a", {"x": 1}, code_version="v", log_path=log)  # identical params still count
    trials.log_trial("b", {"x": 1}, code_version="v", log_path=log)
    assert trials.count_trials(log_path=log) == 4
    assert trials.count_trials("a", log_path=log) == 3
    assert trials.count_trials("zzz", log_path=log) == 0


def test_count_without_file(log):
    assert trials.count_trials(log_path=log) == 0


def test_append_only_prefix_preserved(log):
    trials.log_trial("a", {"x": 1}, code_version="v", log_path=log)
    before = log.read_bytes()
    trials.log_trial("a", {"x": 2}, code_version="v", log_path=log)
    assert log.read_bytes().startswith(before)


def test_default_path_uses_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TCN_ALPHA_DATA", str(tmp_path))
    trials.log_trial("a", {}, code_version="v")
    assert (tmp_path / "trials" / "trials.jsonl").exists()
    assert trials.count_trials() == 1


def test_validation_errors(log):
    with pytest.raises(ValueError):
        trials.log_trial("", {}, log_path=log)
    with pytest.raises(ValueError):
        trials.log_trial("a", {}, returns=[1.0], returns_path="x", log_path=log)
    with pytest.raises(ValueError):
        trials.log_trial("a", {}, returns=[float("nan")], log_path=log)
    assert trials.count_trials(log_path=log) == 0


def test_torn_line_is_skipped_and_not_glued(log):
    trials.log_trial("a", {"x": 1}, code_version="v", log_path=log)
    with open(log, "ab") as f:
        f.write(b'{"experiment": "a", "trunc')  # crashed writer, no newline
    trials.log_trial("a", {"x": 2}, code_version="v", log_path=log)
    with pytest.warns(UserWarning, match="1 unparseable"):
        assert [t["params"]["x"] for t in trials.read_trials(log_path=log)] == [1, 2]


_WORKER = """
import sys
from pathlib import Path
from tcn_alpha.validation import trials
path, wid, n = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
for i in range(n):
    trials.log_trial("c", {"w": wid, "i": i}, returns=[0.0] * 200, code_version="v", log_path=path)
"""


def test_concurrent_writers_lose_nothing(log):
    workers, n = 4, 25
    src = str(Path(trials.__file__).resolve().parents[2])
    env = {**os.environ, "PYTHONPATH": src}
    procs = [
        subprocess.Popen([sys.executable, "-c", _WORKER, str(log), str(w), str(n)], env=env)
        for w in range(workers)
    ]
    assert all(p.wait(timeout=120) == 0 for p in procs)
    lines = log.read_text().splitlines()
    assert len(lines) == workers * n
    recs = [json.loads(line) for line in lines]  # every line intact
    assert len({r["trial_id"] for r in recs}) == workers * n
    assert {(r["params"]["w"], r["params"]["i"]) for r in recs} == {(w, i) for w in range(workers) for i in range(n)}


def test_git_version_returns_str_or_none():
    v = trials.git_version()
    assert v is None or isinstance(v, str)


def test_git_version_cached_per_process(monkeypatch):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="abc123\n" if "rev-parse" in cmd else "", stderr="")

    monkeypatch.setattr(trials.subprocess, "run", fake_run)
    trials.git_version.cache_clear()
    try:
        assert trials.git_version() == "abc123"
        assert trials.git_version() == "abc123"
        assert len(calls) == 2  # rev-parse + status, once
        calls.clear()
        trials.git_version.cache_clear()
        assert trials.git_version() == "abc123" and len(calls) == 2  # cache_clear refreshes
    finally:
        trials.git_version.cache_clear()


def test_log_trial_without_code_version_invokes_git_once(monkeypatch, log):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="deadbeef\n" if "rev-parse" in cmd else " M x\n", stderr="")

    monkeypatch.setattr(trials.subprocess, "run", fake_run)
    trials.git_version.cache_clear()
    try:
        recs = [trials.log_trial("a", {"i": i}, log_path=log) for i in range(5)]
    finally:
        trials.git_version.cache_clear()
    assert len(calls) == 2  # not 10
    assert {r["code_version"] for r in recs} == {"deadbeef-dirty"}


def _torn_log(log):
    trials.log_trial("a", {"x": 1}, code_version="v", log_path=log)
    with open(log, "ab") as f:
        f.write(b'garbage\n{"experiment": "a", "trunc')
    trials.log_trial("a", {"x": 2}, code_version="v", log_path=log)


def test_skipped_lines_warn_with_count(log):
    _torn_log(log)
    with pytest.warns(UserWarning, match=r"2 unparseable"):
        assert trials.count_trials(log_path=log) == 2
    with pytest.warns(UserWarning, match=r"2 unparseable"):
        assert len(trials.read_trials("a", log_path=log)) == 2


def test_clean_log_does_not_warn(log):
    import warnings

    trials.log_trial("a", {}, code_version="v", log_path=log)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert trials.count_trials(log_path=log) == 1


def test_strict_raises_on_unparseable(log):
    _torn_log(log)
    with pytest.raises(ValueError, match="line 2"):
        trials.count_trials(log_path=log, strict=True)
    with pytest.raises(ValueError):
        trials.read_trials(log_path=log, strict=True)
