"""Run the same walk-forward x ensemble jobs locally (CPU / Apple MPS / CUDA) or on Modal (roadmap P4.6).

One job abstraction (`JobSpec`: importable function path, JSON params, fold, seed, purpose) and one
entry point (`run_jobs`). The job function is called as `fn(params, data)` where `data` is a
`DataAccessor` (guarded bar loading plus `.fold`, `.seed`, `.device`); it never sees raw paths and
returns a JSON-able result dict (metrics, optionally `returns`).

Invariants
- Single-writer trial log: only the CALLER of `run_jobs` calls `log_trial`, locally, once per job
  (failures included, status "error"), so the trial count the deflated Sharpe ratio uses is honest.
  Remote containers never write the log.
- Jobs can never open the sealed holdout: the accessor holds no unseal token, purpose "holdout" is
  refused, and every read goes through `splits.load_bars`/`splits.guard`.
- `modal` is imported lazily and only by the modal backend.
"""

from __future__ import annotations

import datetime as dt
import importlib
import json
import random
import re
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tcn_alpha import config
from tcn_alpha.data import splits
from tcn_alpha.validation import trials

_FN_PATH = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")
_ONE_US = dt.timedelta(microseconds=1)


def _iso(t: dt.datetime) -> str:
    return t.isoformat()


@dataclass(frozen=True)
class FoldSpec:
    """JSON-able fold: row positions in the events frame plus the test window (UTC, half-open)."""

    index: int
    train: tuple[int, ...]
    test: tuple[int, ...]
    test_start: str
    test_end: str

    @classmethod
    def from_fold(cls, fold: Any) -> FoldSpec:
        """Build from a `validation.cv.Fold`."""
        return cls(fold.index, tuple(fold.train), tuple(fold.test), _iso(fold.test_start), _iso(fold.test_end))

    def window(self) -> tuple[dt.datetime, dt.datetime]:
        return dt.datetime.fromisoformat(self.test_start), dt.datetime.fromisoformat(self.test_end)


@dataclass(frozen=True)
class JobSpec:
    """Picklable description of one job. The same spec runs unchanged on every backend."""

    fn: str  # "pkg.module:function"
    params: dict[str, Any]
    fold: FoldSpec
    seed: int
    purpose: str = "development"
    instrument: str = "EUR_USD"
    tf: str = "M5"

    def __post_init__(self) -> None:
        if not _FN_PATH.match(self.fn):
            raise ValueError(f"fn must look like 'pkg.module:function', got {self.fn!r}")
        json.dumps(self.params, allow_nan=False)  # params must be JSON-able
        if self.purpose == "holdout":
            raise splits.HoldoutViolation("the runner never opens the sealed holdout; do that outside it")
        splits.check_instrument(self.instrument, self.purpose)
        lo, hi = self.fold.window()
        splits.guard((lo, hi - _ONE_US), self.purpose, instrument=self.instrument)


def make_jobs(
    fn: str, params: dict[str, Any], folds: Iterable[Any], seeds: Sequence[int], **kw: Any
) -> list[JobSpec]:
    """Walk-forward folds x ensemble seeds, in a deterministic order (fold-major)."""
    return [JobSpec(fn, dict(params), FoldSpec.from_fold(f), s, **kw) for f in folds for s in seeds]


def resolve_fn(path: str) -> Callable[..., dict[str, Any]]:
    module, name = path.split(":")
    return getattr(importlib.import_module(module), name)


def pick_device() -> str:
    """mps -> cuda -> cpu; 'cpu' when torch is not installed (it is not a hard dependency)."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)


@dataclass
class DataAccessor:
    """What a job sees instead of paths. Holds NO unseal token, so sealed dates are unreachable."""

    root: Path = field(repr=False)
    spec: JobSpec

    @property
    def fold(self) -> FoldSpec:
        return self.spec.fold

    @property
    def seed(self) -> int:
        return self.spec.seed

    device: str = "cpu"

    def bars(self, start: dt.datetime, end: dt.datetime | None = None, *, tf: str | None = None):
        return splits.load_bars(
            self.spec.instrument, tf or self.spec.tf, start, end, self.spec.purpose, root=self.root
        )


def execute_job(spec: JobSpec, root: Path | str | None = None, device: str | None = None) -> dict[str, Any]:
    """Run one job; never raises. Returns {"status": "ok"|"error", "result": {...}|None, "error": str|None}.

    Pure with respect to the trial log: it does not write it (remote containers run this too).
    """
    try:
        seed_everything(spec.seed)
        data = DataAccessor(Path(root) if root else config.data_dir(), spec, device or pick_device())
        result = resolve_fn(spec.fn)(dict(spec.params), data)
        json.dumps(result, allow_nan=True)  # must be JSON-able to be logged / returned
        return {"status": "ok", "result": result, "error": None}
    except Exception as e:  # noqa: BLE001 - a failed job must still be reported and logged
        return {"status": "error", "result": None, "error": f"{type(e).__name__}: {e}"}


def echo_job(params: dict[str, Any], data: DataAccessor) -> dict[str, Any]:
    """Smoke-test job (importable by process-pool workers): seeded draw, no data access."""
    rng = np.random.default_rng(data.seed)
    return {"metrics": {"draw": float(rng.random()), "fold": data.fold.index}, "returns": [float(rng.normal())]}


def _finite(x: Any) -> Any:
    """Make a structure safe for `log_trial` (allow_nan=False): non-finite floats become None."""
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


def log_outcome(experiment: str, spec: JobSpec, outcome: dict[str, Any], log_path: Path | None) -> dict[str, Any]:
    """Log one job (ok or error) locally. The only place trials are written."""
    res = outcome.get("result") or {}
    metrics = _finite({**res.get("metrics", {}), "status": outcome["status"]})
    if outcome["error"]:
        metrics["error"] = outcome["error"]
    return trials.log_trial(
        experiment,
        {"fn": spec.fn, "params": spec.params, "seed": spec.seed, "purpose": spec.purpose,
         "instrument": spec.instrument, "tf": spec.tf},
        folds=[spec.fold.index],
        returns=_finite(res.get("returns")) if res.get("returns") is not None else None,
        metrics=metrics,
        log_path=log_path,
    )


def _run_local(specs: Sequence[JobSpec], root: Path | None, max_parallel: int, device: str | None):
    if max_parallel <= 1:
        yield from (execute_job(s, root, device) for s in specs)
        return
    with ProcessPoolExecutor(max_workers=max_parallel) as ex:  # spawn on macOS: fn must be importable
        yield from ex.map(execute_job, specs, [root] * len(specs), [device] * len(specs))


# --------------------------------------------------------------------------------------
# Holdout-safe staging: only a dev/val-only extract may ever leave the machine.
# --------------------------------------------------------------------------------------


def build_extract(
    out_dir: Path,
    *,
    instrument: str,
    tfs: Sequence[str],
    start: dt.datetime,
    purpose: str = "development",
    root: Path | None = None,
    split: splits.SplitConfig = splits.SPLIT,
) -> list[Path]:
    """Write per-year parquet files (same layout as `bars.bars_path`) holding ONLY pre-sealed bars.

    Reads go through `splits.load_bars` (end=None means up to the sealed boundary, no token), so the
    guard applies on the request and on the result; the extract is then re-verified by
    `assert_extract_clean`.
    """
    import polars as pl

    from tcn_alpha.data import bars

    written: list[Path] = []
    for tf in tfs:
        df = splits.load_bars(instrument, tf, start, None, purpose, root=root, split=split)
        for year in sorted(set(df["ts_close"].dt.year().to_list())) if df.height else []:
            p = bars.bars_path(Path(out_dir), instrument, tf, year)
            p.parent.mkdir(parents=True, exist_ok=True)
            df.filter(pl.col("ts_close").dt.year() == year).write_parquet(p)
            written.append(p)
    assert_extract_clean(written, split=split)
    return written


def assert_extract_clean(paths: Iterable[Path], *, split: splits.SplitConfig = splits.SPLIT) -> None:
    """Refuse an upload unless every file is a parquet whose timestamps all precede the sealed range."""
    import polars as pl

    for p in map(Path, paths):
        if p.suffix != ".parquet" or p.name.startswith("."):
            raise splits.HoldoutViolation(f"refusing to upload non-parquet/hidden file {p.name!r}")
        df = pl.read_parquet(p)
        for col, dtype in df.schema.items():
            if not isinstance(dtype, pl.Datetime):
                continue
            hi = df[col].max()
            if hi is None:
                continue
            if hi.tzinfo is None:
                hi = hi.replace(tzinfo=dt.timezone.utc)
            if hi >= split.sealed_start:
                raise splits.HoldoutViolation(
                    f"{p.name}: column {col!r} reaches {hi.isoformat()} >= sealed start "
                    f"{split.sealed_start.isoformat()}; sealed data must never be uploaded"
                )


# --------------------------------------------------------------------------------------
# Cost guard
# --------------------------------------------------------------------------------------

# ESTIMATE ONLY, deliberately conservative. Modal bills per second by resource (GPU/CPU/memory); this
# is NOT a quote. Check https://modal.com/pricing and set `rate_usd_per_job_hour` accordingly.
DEFAULT_RATE_USD_PER_JOB_HOUR = 1.50


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class RunPlan:
    backend: str
    n_jobs: int
    est_hours_per_job: float
    rate_usd_per_job_hour: float
    budget_usd: float | None

    @property
    def est_cost_usd(self) -> float:
        return self.n_jobs * self.est_hours_per_job * self.rate_usd_per_job_hour

    def describe(self) -> str:
        return (
            f"[{self.backend}] {self.n_jobs} jobs x {self.est_hours_per_job} h x "
            f"${self.rate_usd_per_job_hour}/job-h = ~${self.est_cost_usd:.2f} (budget ${self.budget_usd}); "
            "rate is an estimate, verify at modal.com/pricing"
        )


def check_budget(plan: RunPlan) -> RunPlan:
    """Raise BudgetExceeded if the estimated cost exceeds the budget (or inputs are unusable)."""
    if plan.budget_usd is None or plan.budget_usd <= 0:
        raise BudgetExceeded("budget_usd is required and must be positive for Modal runs")
    if plan.est_hours_per_job <= 0 or plan.rate_usd_per_job_hour <= 0:
        raise BudgetExceeded("est_hours_per_job and rate_usd_per_job_hour must be positive")
    if plan.est_cost_usd > plan.budget_usd:
        raise BudgetExceeded(f"{plan.describe()} exceeds the budget; refusing to launch")
    return plan


# --------------------------------------------------------------------------------------
# Modal backend (lazy import; never writes the trial log; no secrets in image or params)
# --------------------------------------------------------------------------------------

DEFAULT_VOLUME = "tcn-alpha-extract"
REMOTE_ROOT = "/extract"
_SECRET_MARKERS = ("oanda", ".env", "api_token", "secret", "password")


def _reject_secrets(spec: JobSpec) -> None:
    blob = json.dumps(spec.params).lower()
    if any(m in blob for m in _SECRET_MARKERS):
        raise ValueError("job params look like they carry credentials; jobs need no broker access")


def _remote_entry(spec: JobSpec) -> dict[str, Any]:
    """Runs in the container: reads only the mounted dev/val extract, returns the outcome."""
    return execute_job(spec, REMOTE_ROOT)


def _run_modal(specs, extract_dir, volume_name, gpu, timeout_s, max_parallel, modal=None):
    if modal is None:
        import modal  # noqa: PLC0415 - lazy: local backend and tests never need it
    files = sorted(p for p in extract_dir.rglob("*") if p.is_file())
    assert_extract_clean(files)  # last gate before anything leaves the machine
    vol = modal.Volume.from_name(volume_name, create_if_missing=True)
    with vol.batch_upload(force=True) as batch:
        for p in files:
            batch.put_file(str(p), "/" + p.relative_to(extract_dir).as_posix())
    # Image carries only numpy/polars and the tcn_alpha package source: no Secret, no env, no .env.
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("numpy", "polars")
        .add_local_python_source("tcn_alpha")
    )
    app = modal.App("tcn-alpha-runner")
    fn = app.function(
        image=image, volumes={REMOTE_ROOT: vol}, gpu=gpu, timeout=timeout_s,
        max_containers=max(1, max_parallel), serialized=True,
    )(_remote_entry)
    with app.run():
        raw = list(fn.map(specs, return_exceptions=True))
    return [
        {"status": "error", "result": None, "error": f"{type(r).__name__}: {r}"}
        if isinstance(r, BaseException) else r
        for r in raw
    ]


def run_jobs(
    jobs: Sequence[JobSpec],
    backend: str = "local",
    *,
    experiment: str,
    max_parallel: int = 1,
    log_path: Path | None = None,
    data_root: Path | None = None,
    device: str | None = None,
    budget_usd: float | None = None,
    est_hours_per_job: float = 1.0,
    rate_usd_per_job_hour: float = DEFAULT_RATE_USD_PER_JOB_HOUR,
    dry_run: bool = False,
    extract_dir: Path | None = None,
    volume_name: str = DEFAULT_VOLUME,
    gpu: str | None = None,
    timeout_s: int = 3600,
    modal_module: Any = None,
) -> list[dict[str, Any]] | RunPlan:
    """Execute `jobs` on `backend` and log every one locally. Returns outcomes in job order.

    local: sequential (`max_parallel<=1`) or process pool; device picked mps -> cuda -> cpu.
    modal: needs `budget_usd` and `extract_dir` (a dev/val-only extract from `build_extract`);
    `max_parallel` caps concurrent containers. `modal_module` injects a fake for tests.
    `dry_run=True` prints the plan and its estimated cost and returns the `RunPlan` without
    launching, uploading or logging anything.
    """
    if backend not in ("local", "modal"):
        raise ValueError(f"unknown backend {backend!r}")
    jobs = list(jobs)
    rate = rate_usd_per_job_hour if backend == "modal" else 0.0
    plan = RunPlan(backend, len(jobs), est_hours_per_job, rate, budget_usd)
    if dry_run:
        print(plan.describe())
        return plan
    if backend == "modal":
        check_budget(plan)
        if extract_dir is None:
            raise ValueError("modal backend needs extract_dir (see build_extract)")
        for s in jobs:
            _reject_secrets(s)
        outcomes = _run_modal(
            jobs, Path(extract_dir), volume_name, gpu, timeout_s, max_parallel, modal_module
        )
    else:
        outcomes = _run_local(jobs, data_root, max_parallel, device)
    results = []
    for spec, outcome in zip(jobs, outcomes):
        log_outcome(experiment, spec, outcome, log_path)
        results.append(outcome)
    return results
