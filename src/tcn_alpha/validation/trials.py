"""Append-only trial log: every experiment / parameter variant is one line.

The Deflated Sharpe Ratio and PBO need the honest number of trials, so every
experiment must call `log_trial`. Storage is a JSONL file under the shared
data dir (`config.data_dir()/trials/trials.jsonl`). Writers take an exclusive
`flock` on a sidecar lock file and append one complete line with a single
`os.write` on an O_APPEND descriptor; existing lines are never rewritten.
Unix only (fcntl). Locking is per machine, not across network filesystems.
"""

from __future__ import annotations

import fcntl
import functools
import json
import os
import subprocess
import uuid
import warnings
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tcn_alpha.config import data_dir

SCHEMA_VERSION = 1


def default_log_path() -> Path:
    return data_dir() / "trials" / "trials.jsonl"


def git_version(cwd: Path | None = None) -> str | None:
    """Short description of the code state: '<sha>' or '<sha>-dirty'; None if unavailable.

    Cached per process and per cwd (two subprocesses otherwise run on every log_trial). The
    dirty flag is therefore a snapshot from the first call; use `git_version.cache_clear()` to refresh.
    """
    return _git_version(cwd or Path(__file__).resolve().parent)


@functools.lru_cache(maxsize=None)
def _git_version(cwd: Path) -> str | None:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{sha}-dirty" if dirty else sha


git_version.cache_clear = _git_version.cache_clear  # type: ignore[attr-defined]


def log_trial(
    experiment: str,
    params: Mapping[str, Any],
    *,
    folds: Sequence[Any] | None = None,
    returns: Sequence[float] | None = None,
    returns_path: str | os.PathLike[str] | None = None,
    metrics: Mapping[str, Any] | None = None,
    code_version: str | None = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Append one trial and return the stored record.

    `params` must be the FULL parameter dict (defaults included) so variants are
    distinguishable. `folds` are the split/fold ids used. `returns` (per-period,
    stored inline) or `returns_path` (stored by reference) carry the return
    series needed for DSR/PBO. Values must be JSON-serializable.
    """
    if not experiment:
        raise ValueError("experiment name is required")
    if returns is not None and returns_path is not None:
        raise ValueError("pass returns or returns_path, not both")
    record = {
        "schema": SCHEMA_VERSION,
        "trial_id": uuid.uuid4().hex,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "experiment": experiment,
        "params": dict(params),
        "folds": list(folds) if folds is not None else None,
        "code_version": code_version if code_version is not None else git_version(),
        "returns": [float(x) for x in returns] if returns is not None else None,
        "returns_path": os.fspath(returns_path) if returns_path is not None else None,
        "metrics": dict(metrics) if metrics is not None else {},
    }
    line = (json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode()
    path = log_path or default_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(path.with_name(path.name + ".lock"), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o644)
        try:
            # a previous writer that crashed mid-line would glue onto ours; start a fresh line
            if os.fstat(fd).st_size > 0:
                with open(path, "rb") as f:
                    f.seek(-1, os.SEEK_END)
                    if f.read(1) != b"\n":
                        line = b"\n" + line
            written = os.write(fd, line)
            while written < len(line):  # partial write: finish while still holding the lock
                written += os.write(fd, line[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
    return record


def iter_trials(
    experiment: str | None = None, *, log_path: Path | None = None, strict: bool = False
) -> Iterator[dict[str, Any]]:
    """Yield stored trials in append order.

    Unparseable lines (e.g. a torn final line after a crash) are skipped, but skipping lowers the
    trial count the DSR relies on, so a `UserWarning` with the number skipped is emitted once the
    log is fully read. With `strict=True` the first unparseable line raises `ValueError` instead.
    """
    path = log_path or default_log_path()
    if not path.exists():
        return
    skipped = 0
    with open(path, encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                if strict:
                    raise ValueError(f"unparseable trial log line {lineno} in {path}") from None
                skipped += 1
                continue
            if experiment is None or rec.get("experiment") == experiment:
                yield rec
    if skipped:
        warnings.warn(
            f"{skipped} unparseable line(s) skipped in {path}; the trial count may be understated",
            stacklevel=2,
        )


def read_trials(
    experiment: str | None = None, *, log_path: Path | None = None, strict: bool = False
) -> list[dict[str, Any]]:
    return list(iter_trials(experiment, log_path=log_path, strict=strict))


def count_trials(experiment: str | None = None, *, log_path: Path | None = None, strict: bool = False) -> int:
    """Number of logged trials (every line counts, duplicates included: the DSR needs the honest N)."""
    return sum(1 for _ in iter_trials(experiment, log_path=log_path, strict=strict))
