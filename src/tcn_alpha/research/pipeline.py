"""Gate 2 development-data pipeline: detector suite -> P2.3 setups -> P2.4 labels, per year, in parallel, cached.

    python -m tcn_alpha.research.pipeline --years 2010-2021 --workers 9 [--variants default,rr1,...] [--run-id ID] [--horizon 48]

Output (never git): data_dir()/derived/p2/<run_id>/{manifest.json, <variant>/{y<YEAR>/{candidates,labeled}.parquet,
y<YEAR>/meta.json, candidates_all.parquet, labeled_all.parquet}} for the 5 pre-registered variants (VARIANTS; d-d3c6 +
d-0c31). Per year the bars and detector suite are computed once and shared by all variants. `candidates*` is the P2.3 frame (baselines CLI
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
from types import MappingProxyType
from typing import Any, Mapping

import polars as pl

from tcn_alpha import config
from tcn_alpha.backtest.costs import CostModel
from tcn_alpha.backtest.engine import load_data
from tcn_alpha.data import news, splits
from tcn_alpha.labels.barrier import label_candidates
from tcn_alpha.labels.setups import SetupParams, generate_setups_ex, run_inputs

UTC = dt.timezone.utc
INSTRUMENT = "EUR_USD"
PREREG = "d-d3c6+d-0c31"  # pre-registered variant set: any change needs a new user decision citing these
VARIANTS: Mapping[str, Mapping[str, Any]] = MappingProxyType({k: MappingProxyType(v) for k, v in {
    "default": {}, "rr1": {"min_rr": 1.0}, "nohtf": {"require_htf": False},
    "rr1_nohtf": {"min_rr": 1.0, "require_htf": False}, "wide": {"s1_swing_scales": ("int", "ext"), "require_htf": False},
}.items()})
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


def make_params(variant: str, warmup_days: int = 45) -> SetupParams:
    """SetupParams for a pre-registered variant. A missing field is an error, never silently dropped."""
    if variant not in VARIANTS:
        raise KeyError(f"unknown variant {variant!r}; pre-registered ({PREREG}): {sorted(VARIANTS)}")
    have = {f.name for f in dataclasses.fields(SetupParams)}
    missing = sorted(set(VARIANTS[variant]) - have)
    if missing:
        raise ValueError(f"variant {variant!r} ({PREREG}) needs SetupParams field(s) {missing} which do not exist yet")
    return SetupParams(**VARIANTS[variant], warmup_days=float(warmup_days))


def vdir(out_dir: Path, variant: str, year: int | None = None) -> Path:
    return out_dir / variant if year is None else out_dir / variant / f"y{year}"


def build_year(year: int, tf: str = "M5", variants: tuple[str, ...] | None = None, horizon: int = DEFAULT_HORIZON,
               warmup_days: int = 45, out_dir: Path | None = None, *, tail_days: int = 14, max_wallclock: dt.timedelta | None = None,
               costs: CostModel | None = None, weekend_exit: bool = True) -> dict[str, dict]:
    """Build, write and return {variant: meta} for one development year. Raises HoldoutViolation outside [dev_start, dev_end).

    Bars are loaded and the detector suite is run ONCE; every variant reuses them (the suite is a function of bars, tf
    and the news calendar only: setups.run_inputs / generate_setups_ex read SetupParams solely inside _Gen), then
    generates setups and labels with its own params."""
    t_start = time.perf_counter()
    dev = splits.SPLIT
    y0, y1 = dt.datetime(year, 1, 1, tzinfo=UTC), dt.datetime(year + 1, 1, 1, tzinfo=UTC)
    splits.guard((y0, y1 - _ONE_US), "development", instrument=INSTRUMENT)  # refuses 2022+ (and < 2010) up front
    plist = {v: make_params(v, warmup_days) for v in (variants or tuple(VARIANTS))}
    load_from = max(dev.dev_start, y0 - dt.timedelta(days=warmup_days))
    label_to = min(dev.dev_end, y1 + dt.timedelta(days=tail_days))  # censor at the dev boundary, never beyond
    out_dir = out_dir or default_out_dir(f"adhoc-{year}")
    gen_bars = splits.load_bars(INSTRUMENT, tf, load_from, y1, "development")  # setup generation: never past Y+1
    suite = run_inputs(gen_bars, tf, news.load_events())
    label_bars, s5 = load_data(INSTRUMENT, tf, y0, label_to, "development")  # labels only: may read past Y+1
    s5 = s5.select(S5_COLS)
    costs = costs or CostModel.from_data_root(config.data_dir(), INSTRUMENT)
    shared_s = round(time.perf_counter() - t_start, 2)
    git_sha, dirty = _git("rev-parse", "HEAD"), _git("status", "--porcelain", "--", ".") != ""
    metas = {}
    for v, p in plist.items():
        t_v = time.perf_counter()
        ydir = vdir(out_dir, v, year)
        ydir.mkdir(parents=True, exist_ok=True)
        res = generate_setups_ex(gen_bars, tf, p, suite=suite)
        all_cands = res.candidates
        cands = all_cands.filter((pl.col("known_at") >= y0) & (pl.col("known_at") < y1))
        labeled = label_candidates(cands, label_bars, s5, horizon=horizon, max_wallclock=max_wallclock, costs=costs,
                                   weekend_exit=weekend_exit)
        _write(cands, ydir / "candidates.parquet")
        _write(labeled, ydir / "labeled.parquet")
        reasons = labeled["exit_reason"].value_counts() if labeled.height else pl.DataFrame({"exit_reason": [], "count": []})
        metas[v] = meta = {
            "year": year, "variant": v, "overrides": dict(VARIANTS[v]), "prereg": PREREG, "tf": tf, "instrument": INSTRUMENT,
            "git_sha": git_sha, "src_dirty": dirty, "setup_params": p.as_dict(), "trial_key": p.trial_key(),
            "label": {"horizon": horizon, "max_wallclock_s": max_wallclock.total_seconds() if max_wallclock else None,
                      "costs": "CostModel.from_data_root", "tail_days": tail_days, "weekend_exit": weekend_exit},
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
            "shared_load_suite_s": shared_s, "runtime_s": round(time.perf_counter() - t_v, 2),
            "suite_seconds": {k: round(x, 2) for k, x in suite.seconds.items()},
        }
        (ydir / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    return metas


def default_out_dir(run_id: str) -> Path:
    return config.data_dir() / "derived" / "p2" / run_id


def build_all(years: list[int], workers: int | None = None, *, run_id: str, variants: tuple[str, ...] | None = None, **kw) -> dict:
    """Years in parallel processes (workers<=1 runs in-process), then per-variant concatenation in year order + manifest."""
    t0 = time.perf_counter()
    years, variants = sorted(set(years)), tuple(dict.fromkeys(variants or VARIANTS))
    for y in years:  # fail before spawning anything
        splits.guard((dt.datetime(y, 1, 1, tzinfo=UTC), dt.datetime(y + 1, 1, 1, tzinfo=UTC) - _ONE_US), "development", instrument=INSTRUMENT)
    for v in variants:
        make_params(v)  # unknown variant / missing SetupParams field fails here, before any work
    out_dir = default_out_dir(run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = default_workers() if workers is None else max(1, min(workers, len(years)))
    kw = {**kw, "out_dir": out_dir, "variants": variants}
    if workers == 1:
        per_year = [build_year(y, **kw) for y in years]
    else:
        with ProcessPoolExecutor(workers) as ex:
            futs = [ex.submit(build_year, y, **kw) for y in years]
            per_year = [f.result() for f in futs]  # re-raises the first worker failure
    first = per_year[0][variants[0]]
    vman = {}
    for v in variants:
        for name in ("candidates", "labeled"):
            _write(pl.concat([pl.read_parquet(vdir(out_dir, v, y) / f"{name}.parquet") for y in years]), vdir(out_dir, v) / f"{name}_all.parquet")
        ms = [m[v] for m in per_year]
        vman[v] = {
            "overrides": dict(VARIANTS[v]), "setup_params": ms[0]["setup_params"], "trial_key": ms[0]["trial_key"],
            "counts": {k: sum(m["counts"][k] for m in ms) for k in ("bars_in_year", "candidates", "labeled", "labeled_resolved", "censored", "blocked")},
            "files": {n: file_sha256(vdir(out_dir, v) / n) for n in ("candidates_all.parquet", "labeled_all.parquet")},
            "per_year": {m["year"]: {"runtime_s": m["runtime_s"], "sha256": m["sha256"],
                                     **{k: m["counts"][k] for k in ("bars_in_year", "candidates", "labeled", "censored", "blocked")}} for m in ms},
        }
    manifest = {
        "run_id": run_id, "provisional_until": "Gate 1 applied", "prereg": PREREG, "git_sha": first["git_sha"], "years": years,
        "workers": workers, "tf": first["tf"], "label": first["label"], "variants": vman, "wall_s": round(time.perf_counter() - t0, 2),
        "sum_year_runtime_s": round(sum(ms["runtime_s"] + ms["shared_load_suite_s"] / len(variants) for m in per_year for ms in m.values()), 2),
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
    ap.add_argument("--variants", default=",".join(VARIANTS), help=f"comma list of {sorted(VARIANTS)} (default: all, {PREREG})")
    ap.add_argument("--tf", default="M5")
    ap.add_argument("--horizon", type=int, default=DEFAULT_HORIZON, help="vertical barrier in entry-TF bars")
    ap.add_argument("--warmup-days", type=int, default=45)
    a = ap.parse_args(argv)
    years = parse_years(a.years)
    run_id = a.run_id or f"p2-{_git('rev-parse', '--short', 'HEAD')}-{a.tf}-{years[0]}-{years[-1]}"
    m = build_all(years, a.workers, run_id=run_id, variants=tuple(a.variants.split(",")), tf=a.tf, horizon=a.horizon, warmup_days=a.warmup_days)
    print(json.dumps({"run_id": m["run_id"], "wall_s": m["wall_s"], "variants": {v: x["files"] for v, x in m["variants"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
