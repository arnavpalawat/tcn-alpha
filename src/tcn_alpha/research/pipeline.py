"""Gate 2 development-data pipeline: detector suite -> P2.3 setups -> P2.4 labels, per year, in parallel, cached.

    python -m tcn_alpha.research.pipeline --years 2010-2021 --workers 9 [--run-id ID] [--tf M5] [--horizon 48]

Output (never git): data_dir()/derived/p2/<run_id>/{y<YEAR>/{candidates,labeled}.parquet, y<YEAR>/meta.json,
candidates_all.parquet, labeled_all.parquet, manifest.json}. `candidates*` is the P2.3 frame (baselines CLI
`--candidates`); `labeled*` is the same rows plus the P2.4 label columns (premise CLI `--candidates`).

Per-year rule: the suite and the setup generator see ONLY bars with ts_close in [max(dev_start, Y-warmup_days), Y+1).
Candidates are kept when S4 known_at is in [Y, Y+1). Labels may read forward into Y+1.. (labels only, never setup
generation) up to `tail_days`, always clipped to dev_end: a label that cannot resolve before 2022-01-01 is
censored there. All data goes through splits.load_bars / backtest.engine.load_data (purpose="development").

Approximation (per-year runs are NOT identical to one continuous run): detector state starts cold at
Y-warmup_days, so levels/HTF state older than that are absent. SetupParams.warmup_days is set to the load warm-up, so
the `warmup` flag only marks rows near the start of the loaded input (true only for early 2010 in practice).
Horizon: no CLI/doc default exists (baselines --horizon is required, premise uses its own target), so the default
here is 48 entry-TF bars (= premise zone-target horizon_bars) with no max_wallclock, as the baselines labeller;
both are recorded in every meta.json.

PROVISIONAL until Gate 1 is applied: `git_sha` in the manifest identifies the detector code to invalidate against.
Does not log trials (fixed default parameters are generation, not an experiment).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl

from tcn_alpha import config
from tcn_alpha.backtest.costs import CostModel
from tcn_alpha.backtest.engine import load_data
from tcn_alpha.data import news, splits
from tcn_alpha.labels.barrier import label_candidates
from tcn_alpha.labels.setups import SetupParams, generate_setups_ex, run_inputs

UTC = dt.timezone.utc
INSTRUMENT = "EUR_USD"
DEFAULT_HORIZON = 48
S5_COLS = ["ts", *[f"{s}_{k}" for s in ("bid", "ask") for k in "ohlc"]]
_ONE_US = dt.timedelta(microseconds=1)


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(df: pl.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.write_parquet(tmp)
    os.replace(tmp, path)


def year_dir(out_dir: Path, year: int) -> Path:
    return out_dir / f"y{year}"


def build_year(year: int, tf: str = "M5", params: SetupParams | None = None, horizon: int = DEFAULT_HORIZON, warmup_days: int = 45,
               out_dir: Path | None = None, *, tail_days: int = 14, max_wallclock: dt.timedelta | None = None,
               costs: CostModel | None = None) -> dict:
    """Build, write and return the meta of one development year. Raises HoldoutViolation outside [dev_start, dev_end)."""
    t_start = time.perf_counter()
    dev = splits.SPLIT
    y0, y1 = dt.datetime(year, 1, 1, tzinfo=UTC), dt.datetime(year + 1, 1, 1, tzinfo=UTC)
    splits.guard((y0, y1 - _ONE_US), "development", instrument=INSTRUMENT)  # refuses 2022+ (and < 2010) up front
    load_from = max(dev.dev_start, y0 - dt.timedelta(days=warmup_days))
    label_to = min(dev.dev_end, y1 + dt.timedelta(days=tail_days))  # censor at the dev boundary, never beyond
    p = dataclasses.replace(params or SetupParams(), warmup_days=float(warmup_days))
    out_dir = out_dir or default_out_dir(f"adhoc-{year}")
    ydir = year_dir(out_dir, year)
    ydir.mkdir(parents=True, exist_ok=True)

    gen_bars = splits.load_bars(INSTRUMENT, tf, load_from, y1, "development")  # setup generation: never past Y+1
    suite = run_inputs(gen_bars, tf, news.load_events())
    res = generate_setups_ex(gen_bars, tf, p, suite=suite)
    all_cands = res.candidates
    cands = all_cands.filter((pl.col("known_at") >= y0) & (pl.col("known_at") < y1))
    label_bars, s5 = load_data(INSTRUMENT, tf, y0, label_to, "development")  # labels only: may read past Y+1
    s5 = s5.select(S5_COLS)
    costs = costs or CostModel.from_data_root(config.data_dir(), INSTRUMENT)
    labeled = label_candidates(cands, label_bars, s5, horizon=horizon, max_wallclock=max_wallclock, costs=costs)
    _write(cands, ydir / "candidates.parquet")
    _write(labeled, ydir / "labeled.parquet")
    reasons = labeled["exit_reason"].value_counts() if labeled.height else pl.DataFrame({"exit_reason": [], "count": []})
    meta = {
        "year": year, "tf": tf, "instrument": INSTRUMENT, "git_sha": _git("rev-parse", "HEAD"),
        "src_dirty": _git("status", "--porcelain", "--", ".") != "", "setup_params": p.as_dict(), "trial_key": p.trial_key(),
        "label": {"horizon": horizon, "max_wallclock_s": max_wallclock.total_seconds() if max_wallclock else None,
                  "costs": "CostModel.from_data_root", "tail_days": tail_days},
        "warmup_days": warmup_days, "load_from": load_from.isoformat(), "label_bars_to": label_to.isoformat(),
        "counts": {
            "bars_in_year": gen_bars.filter(pl.col("ts_close") >= y0).height, "bars_loaded": gen_bars.height,
            "candidates_generated": all_cands.height, "candidates": cands.height, "labeled": labeled.height,
            "labeled_resolved": labeled.filter(~pl.col("censored") & (pl.col("exit_reason") != "entry_beyond_barrier")).height,
            "censored": int(labeled["censored"].sum() or 0), "warmup_flagged": int(cands["warmup"].sum() or 0),
            "blocked": sum(res.drops.values()), "drops": dict(res.drops), "funnel": dict(res.funnel),
            "exit_reasons": {r: n for r, n in reasons.iter_rows()},
        },
        "max_t1": labeled["t1"].max().isoformat() if labeled.height and labeled["t1"].max() else None,
        "sha256": {n: file_sha256(ydir / n) for n in ("candidates.parquet", "labeled.parquet")},
        "runtime_s": round(time.perf_counter() - t_start, 2), "suite_seconds": {k: round(v, 2) for k, v in suite.seconds.items()},
    }
    (ydir / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    return meta


def default_out_dir(run_id: str) -> Path:
    return config.data_dir() / "derived" / "p2" / run_id


def build_all(years: list[int], workers: int | None = None, *, run_id: str, **kw) -> dict:
    """Years in parallel processes (workers<=1 runs in-process), then concatenate in year order + manifest."""
    t0 = time.perf_counter()
    years = sorted(set(years))
    for y in years:  # fail before spawning anything
        splits.guard((dt.datetime(y, 1, 1, tzinfo=UTC), dt.datetime(y + 1, 1, 1, tzinfo=UTC) - _ONE_US), "development", instrument=INSTRUMENT)
    out_dir = default_out_dir(run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = default_workers() if workers is None else max(1, min(workers, len(years)))
    kw = {**kw, "out_dir": out_dir}
    if workers == 1:
        metas = [build_year(y, **kw) for y in years]
    else:
        with ProcessPoolExecutor(workers) as ex:
            futs = [ex.submit(build_year, y, **kw) for y in years]
            metas = [f.result() for f in futs]  # re-raises the first worker failure
    for name in ("candidates", "labeled"):
        _write(pl.concat([pl.read_parquet(year_dir(out_dir, y) / f"{name}.parquet") for y in years]), out_dir / f"{name}_all.parquet")
    manifest = {
        "run_id": run_id, "provisional_until": "Gate 1 applied", "git_sha": metas[0]["git_sha"], "years": years, "workers": workers,
        "tf": metas[0]["tf"], "setup_params": metas[0]["setup_params"], "label": metas[0]["label"],
        "wall_s": round(time.perf_counter() - t0, 2), "sum_year_runtime_s": round(sum(m["runtime_s"] for m in metas), 2),
        "files": {n: file_sha256(out_dir / n) for n in ("candidates_all.parquet", "labeled_all.parquet")},
        "per_year": {m["year"]: {"runtime_s": m["runtime_s"], **{k: m["counts"][k] for k in ("bars_in_year", "candidates", "labeled", "censored", "blocked")},
                                 "sha256": m["sha256"]} for m in metas},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return manifest


def default_workers() -> int:
    return max(1, min(12, (os.cpu_count() or 2) - 1))


def parse_years(s: str) -> list[int]:
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tcn_alpha.research.pipeline", description=__doc__.split("\n")[0])
    ap.add_argument("--years", default="2010-2021", help="YYYY or YYYY-YYYY (inclusive); only development years are allowed")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--tf", default="M5")
    ap.add_argument("--horizon", type=int, default=DEFAULT_HORIZON, help="vertical barrier in entry-TF bars")
    ap.add_argument("--warmup-days", type=int, default=45)
    a = ap.parse_args(argv)
    years = parse_years(a.years)
    run_id = a.run_id or f"p2-{_git('rev-parse', '--short', 'HEAD')}-{a.tf}-{years[0]}-{years[-1]}"
    m = build_all(years, a.workers, run_id=run_id, tf=a.tf, horizon=a.horizon, warmup_days=a.warmup_days)
    print(json.dumps({k: m[k] for k in ("run_id", "wall_s", "files")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
