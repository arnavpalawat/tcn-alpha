"""Gate 1 evidence: run every detector over the same bars, sanity-check the output, render sign-off charts.

    python -m tcn_alpha.smc.suite --instrument EUR_USD --tf M5 --start 2010-03-01 --end 2010-03-15 [--charts N] [--out DIR]

Bars come ONLY from `tcn_alpha.data.splits.load_bars(..., purpose="development")` (the holdout guard refuses
anything else), or with `--source candles` from S5 candles built in memory by `bars.make_bars` (in-session only;
the candles go through `splits.guard(purpose="development")` first; `--warmup-days` of earlier candles feed the
detectors, stats cover the window only, NaN rates are reported raw (warm-up included) and after warm-up). Artifacts go to data_dir()/derived/detectors/<run>/ (never git): events.parquet,
state_updates.parquet, features.parquet, summary.json, charts/*.html.

Adding a detector = one line in `DETECTORS`. HTF alignment and order blocks are picked up automatically once
`tcn_alpha.smc.htf` / `tcn_alpha.smc.orderblock` exist (ImportError is swallowed, so main stays green without them).
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from tcn_alpha import config
from tcn_alpha.data import bars as bars_mod
from tcn_alpha.data import candles, splits
from tcn_alpha.smc.core import Detector, run_detector
from tcn_alpha.smc.dealing_range import DealingRange
from tcn_alpha.smc.displacement import Displacement
from tcn_alpha.smc.equal_levels import EqualLevels
from tcn_alpha.smc.fvg import FVG
from tcn_alpha.smc.registry import LevelRegistry
from tcn_alpha.smc.sessions import SessionFeatures
from tcn_alpha.smc.structure import MarketStructure
from tcn_alpha.smc.sweep import SweepDetector
from tcn_alpha.smc.swings import SwingPivots
from tcn_alpha.smc.testing import check_t1
from tcn_alpha.viz.chart import render
from tcn_alpha.viz.events import to_utc

DETECTORS: dict[str, Callable[[str], Detector]] = {
    "sessions": SessionFeatures, "registry": lambda tf: LevelRegistry(tf, swings="own"), "swings": SwingPivots, "displacement": Displacement,
    "fvg": FVG, "structure": MarketStructure, "dealing_range": DealingRange, "equal_levels": EqualLevels,
    "sweep": SweepDetector,
}
_OPTIONAL = {"htf": ("tcn_alpha.smc.htf", "HTFAlignment"), "orderblocks": ("tcn_alpha.smc.orderblock", "OrderBlocks")}
for _n, (_mod, _cls) in _OPTIONAL.items():  # not on main yet; the lead lands them later
    try:
        DETECTORS[_n] = getattr(importlib.import_module(_mod), _cls)
    except ImportError:
        pass

TS = "ts_close"


@dataclass
class SuiteResult:
    events: pl.DataFrame  # + `detector` column
    state_updates: pl.DataFrame  # + `detector` column
    features: pl.DataFrame  # ts_close + every detector's feature columns (names unique, see _join_features)
    seconds: dict[str, float]  # per-detector wall time


# Columns a detector may deliberately re-emit from another: {column: (owner, embedded_in)}. Values must be identical.
EMBEDDED_FEATURES = {c: ("displacement", "structure") for c in ("disp", "disp_dir", "disp_score", "disp_move", "spread_flag")}


def _join_features(frames: Sequence[tuple[str, pl.DataFrame]]) -> pl.DataFrame:
    """Join per-detector feature frames [(detector, frame)] on ts_close (all share the same bars: an exact key join, no
    event time involved). A column may appear in two detectors ONLY if declared in EMBEDDED_FEATURES for exactly that
    pair, and then its values (dtype and NaN-position included) must be equal; any other duplicate is a collision."""
    out, owner = frames[0][1], {c: frames[0][0] for c in frames[0][1].columns if c != TS}
    for name, f in frames[1:]:
        dup = [c for c in f.columns if c in owner]
        for c in dup:
            if set(EMBEDDED_FEATURES.get(c, ())) != {owner[c], name}:
                raise AssertionError(f"feature column {c!r} emitted by both {owner[c]!r} and {name!r} (not an allowed embedding)")
            j = out.select(TS, c).join(f.select(TS, c), on=TS, suffix="_r").with_columns(pl.col(pl.Float32, pl.Float64).fill_nan(None))
            if not j[c].equals(j[f"{c}_r"], check_dtypes=True):
                raise AssertionError(f"feature column {c!r} emitted by two detectors with different values")
        owner.update({c: name for c in f.columns if c != TS and c not in owner})
        out = out.join(f.drop(dup), on=TS, how="left", maintain_order="left")
    return out


def run_suite(bars: pl.DataFrame, tf: str, names: Sequence[str] | None = None) -> SuiteResult:
    names = list(names or DETECTORS)
    evs, ups, feats, secs = [], [], [], {}
    for n in names:
        t = time.perf_counter()
        r = run_detector(DETECTORS[n](tf), bars)
        secs[n] = time.perf_counter() - t
        evs.append(r.events.with_columns(detector=pl.lit(n)))
        ups.append(r.state_updates.with_columns(detector=pl.lit(n)))
        feats.append((n, r.features))
    events, updates = pl.concat(evs), pl.concat(ups)
    assert events["event_id"].n_unique() == events.height, "event_id collision across detectors"
    return SuiteResult(events, updates, _join_features(feats), secs)


# ----------------------------------------------------------------------------- sanity checks

def check_t4_events(events: pl.DataFrame, updates: pl.DataFrame | None = None) -> int:
    """T4 over a whole events table: known_at >= anchor_at; state updates are not older than their event.
    Returns the number of events checked; raises AssertionError listing offenders."""
    bad = events.filter(pl.col("known_at") < pl.col("anchor_at"))
    assert bad.height == 0, f"T4: {bad.height} events with known_at < anchor_at, e.g. {bad['event_id'][:3].to_list()}"
    if updates is not None and updates.height:
        j = updates.join(events.select("event_id", ev_known="known_at"), on="event_id", how="left")
        assert j["ev_known"].null_count() == 0, "T4: state update for unknown event"
        assert (j["known_at"] >= j["ev_known"]).all(), "T4: state update older than its event"
    return events.height


def _label(attrs: str, typ: str) -> str:
    a = json.loads(attrs)
    return "/".join([typ, *(str(a[k]) for k in ("scale", "group") if k in a)])


def event_rates(events: pl.DataFrame, bars: pl.DataFrame) -> list[dict]:
    """Per label (type[/scale][/group]): total, mean per bar-day, busiest day, and the busiest UTC hour's share
    (a rollover/session artefact shows up as one hour holding most events)."""
    n_days = max(bars[TS].dt.date().n_unique(), 1)
    if events.height == 0:
        return []
    if "detector" not in events.columns:
        events = events.with_columns(detector=pl.lit("-"))
    ev = events.with_columns(
        label=pl.struct("attrs", "type").map_elements(lambda s: _label(s["attrs"], s["type"]), return_dtype=pl.String),
        day=pl.col("known_at").dt.date(), hour=pl.col("known_at").dt.hour())
    rows = []
    for (det, lab), g in ev.group_by(["detector", "label"], maintain_order=True):
        hrs = g["hour"].value_counts().sort("count", descending=True)
        rows.append({"detector": det, "label": lab, "total": g.height, "per_day": g.height / n_days,
                     "max_day": g["day"].value_counts()["count"].max(), "top_utc_hour": int(hrs["hour"][0]),
                     "top_hour_share": hrs["count"][0] / g.height})
    return sorted(rows, key=lambda r: (r["detector"], r["label"]))


def sweep_class_rates(events: pl.DataFrame, updates: pl.DataFrame, n_days: int) -> dict[str, float]:
    """Sweeps per day by resolved class and group (class comes from the delayed state update, a TARGET not a feature)."""
    sw = events.filter(pl.col("type") == "sweep_breach").select("event_id", "attrs")
    if sw.height == 0:
        return {}
    u = updates.filter(pl.col("event_id").is_in(sw["event_id"].implode())).select("event_id", "changes")
    out: dict[str, float] = defaultdict(float)
    cls = {r["event_id"]: json.loads(r["changes"]).get("resolved_class") for r in u.iter_rows(named=True)}
    for r in sw.iter_rows(named=True):
        out[f"{json.loads(r['attrs']).get('group')}/{cls.get(r['event_id'], 'unresolved')}"] += 1 / n_days
    return dict(sorted(out.items()))


def nan_rates(features: pl.DataFrame) -> dict[str, float]:
    """Fraction of rows that are null or NaN, per feature column (all columns, sorted worst first)."""
    n = max(features.height, 1)
    out = {}
    for c, dt_ in features.schema.items():
        if c == TS:
            continue
        bad = features[c].null_count() + (features[c].is_nan().sum() if dt_.is_float() else 0)
        out[c] = bad / n
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


SPOT_EDGE_CUTS, SPOT_FORK_POINTS = 40, 200  # real-data runtime bounds (see testing.check_t1)


def t1_truncation(factory: Callable[..., Detector], bars: pl.DataFrame, k: int = 50, seed: int = 0) -> str | None:
    """T1 on one detector via testing.check_t1: determinism + k random and structural truncation cuts + the dense
    fork look-ahead check on <= SPOT_FORK_POINTS bars. Returns None or the failure text."""
    try:
        check_t1(factory, bars, n_trials=k, seed=seed, max_edge_cuts=SPOT_EDGE_CUTS, max_fork_points=SPOT_FORK_POINTS)
    except AssertionError as e:
        return str(e)[:300]
    return None


def t1_spot_check(bars: pl.DataFrame, tf: str, names: Sequence[str] | None = None, k: int = 50, seed: int = 0) -> dict[str, dict]:
    """Real-data T1 for each detector. Returns {name: {ok, seconds, error}}."""
    res = {}
    for n in names or DETECTORS:
        t = time.perf_counter()
        err = t1_truncation(lambda n=n: DETECTORS[n](tf), bars, k, seed)
        res[n] = {"ok": err is None, "seconds": time.perf_counter() - t, "error": err}
    return res


# ----------------------------------------------------------------------------- charts

def chart_windows(events: pl.DataFrame, bars: pl.DataFrame, n: int, half: int = 100) -> list[tuple[str, str, dt.datetime, dt.datetime]]:
    """Up to n (detector, type, t0, t1) windows of 2*half bars, each centred on the median-time event of its
    type. Round 1 = the most frequent type of every detector family; round 2 = remaining types."""
    ts = bars[TS].to_list()
    by: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for (det, typ), g in events.group_by(["detector", "type"]):
        by[det].append((typ, g.height))
    queue: list[tuple[str, str]] = []
    ranked = {d: [t for t, _ in sorted(v, key=lambda x: -x[1])] for d, v in by.items()}
    for rnd in range(max((len(v) for v in ranked.values()), default=0)):
        queue += [(d, v[rnd]) for d, v in sorted(ranked.items()) if rnd < len(v)]
    out = []
    for det, typ in queue[:n]:
        k = events.filter((pl.col("detector") == det) & (pl.col("type") == typ)).sort("known_at")["known_at"].to_list()
        step = sorted(b - a for a, b in zip(ts, ts[1:]))[len(ts) // 2]
        for centre in sorted(k, key=lambda c: (c.isoweekday() not in (2, 3, 4), abs(k.index(c) - len(k) // 2))):  # mid-week, near the median event first
            i = min(max(sum(1 for t in ts if t < centre), half), max(len(ts) - 1 - half, half))
            lo, hi = ts[max(i - half, 0)], ts[min(i + half, len(ts) - 1)]
            if hi - lo <= 1.5 * 2 * half * step:  # skip windows that straddle a weekend gap
                break
        out.append((det, typ, lo, hi))
    return out


def render_charts(res: SuiteResult, bars: pl.DataFrame, tf: str, out_dir: Path, n: int, errors: list[str] | None = None) -> list[str]:
    """Render up to n charts. A chart that cannot be built (malformed event, e.g. ended_at < known_at) is recorded in
    `errors` and skipped so one bad event does not lose the whole run's summary."""
    paths = []
    for old in out_dir.glob("*.html"):  # a rerun replaces the set, never mixes two runs
        old.unlink()
    for det, typ, t0, t1 in chart_windows(res.events, bars, n):
        p = out_dir / f"{det}__{typ}__{t0:%Y%m%dT%H%M}.html"
        try:
            render(bars, res.events, t0, t1, tf, p, state_updates=res.state_updates, title=f"{det}/{typ} {tf} {t0:%Y-%m-%d %H:%M} to {t1:%H:%M} UTC")
        except ValueError as e:
            if errors is None:
                raise
            errors.append(f"{det}/{typ} {t0:%Y-%m-%dT%H:%M}: {e}")
            continue
        paths.append(str(p))
    return paths


# ----------------------------------------------------------------------------- CLI

def load_candle_bars(instrument: str, tf: str, t0: dt.datetime, t1: dt.datetime, warmup_days: int) -> pl.DataFrame:
    """In-memory in-session bars from S5 candles over [t0 - warmup, t1), development years only. Bars labelled
    by ts_close; a bar closing after t1 is dropped (its candles would be cut)."""
    lo = max(t0 - dt.timedelta(days=warmup_days), splits.SPLIT.dev_start)
    c = candles.load(config.data_dir(), instrument, "S5", lo.date(), t1.date() + dt.timedelta(days=1))
    c = c.filter(pl.col("ts") < t1)
    splits.guard(c, "development", instrument=instrument, time_cols=("ts",))
    if c.height == 0:
        return pl.DataFrame(schema={TS: pl.Datetime("us", "UTC")})
    b = bars_mod.make_bars(c, tf).filter((pl.col(TS) >= lo) & (pl.col(TS) < t1))
    return splits.guard(b, "development", instrument=instrument)


def window_result(res: SuiteResult, t0: dt.datetime) -> SuiteResult:
    """Restrict a warm-up-inclusive run to the reporting window (events known at/after t0)."""
    ev = res.events.filter(pl.col("known_at") >= t0)
    up = res.state_updates.filter(pl.col("event_id").is_in(ev["event_id"].implode()))
    return SuiteResult(ev, up, res.features.filter(pl.col(TS) >= t0), res.seconds)


def summarize(res: SuiteResult, bars: pl.DataFrame) -> dict:
    n_days = max(bars[TS].dt.date().n_unique(), 1)
    return {"bars": bars.height, "days": n_days, "t4_events_checked": check_t4_events(res.events, res.state_updates),
            "detector_seconds": res.seconds, "event_rates": event_rates(res.events, bars),
            "sweep_per_day": sweep_class_rates(res.events, res.state_updates, n_days), "nan_rates": nan_rates(res.features)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tcn_alpha.smc.suite", description=__doc__.splitlines()[0])
    p.add_argument("--instrument", default="EUR_USD")
    p.add_argument("--tf", required=True)
    p.add_argument("--start", required=True, help="UTC, inclusive (development years 2010-2021 only)")
    p.add_argument("--end", required=True, help="UTC, exclusive")
    p.add_argument("--charts", type=int, default=12)
    p.add_argument("--out", type=Path)
    p.add_argument("--t1-cuts", type=int, default=50, help="random cuts (+ structural cuts + fork check) for the T1 spot-check (0 = skip)")
    p.add_argument("--detectors", nargs="*")
    p.add_argument("--source", choices=("bars", "candles"), default="bars", help="bars = on-disk bars; candles = S5 -> bars in memory")
    p.add_argument("--warmup-days", type=int, help="earlier days fed to the detectors, not reported (default 30; 0 = none)")
    a = p.parse_args(argv)
    t0, t1 = to_utc(a.start), to_utc(a.end)
    if t0 < splits.SPLIT.dev_start or t1 > splits.SPLIT.dev_end:  # the guard only seals the holdout; sign-off is dev years only
        raise SystemExit(f"window must lie inside the development split {splits.SPLIT.dev_start:%Y-%m-%d}..{splits.SPLIT.dev_end:%Y-%m-%d}")
    wu = 30 if a.warmup_days is None else a.warmup_days
    if a.source == "candles":
        bars = load_candle_bars(a.instrument, a.tf, t0, t1, wu)
    else:  # warm-up bars come from the same guarded loader, clipped to the development start
        bars = splits.load_bars(a.instrument, a.tf, max(t0 - dt.timedelta(days=wu), splits.SPLIT.dev_start), t1, purpose="development")
    if bars.height == 0:
        raise SystemExit(f"no bars for {a.instrument} {a.tf} {a.start}..{a.end} ({a.source}) under {config.data_dir()}")
    out = a.out or config.data_dir() / "derived" / "detectors" / f"{a.instrument}_{a.tf}_{t0:%Y%m%d}_{t1:%Y%m%d}"
    out.mkdir(parents=True, exist_ok=True)
    full = run_suite(bars, a.tf, a.detectors)
    res, win = window_result(full, t0), bars.filter(pl.col(TS) >= t0)
    summary = {"instrument": a.instrument, "tf": a.tf, "start": t0.isoformat(), "end": t1.isoformat(), "source": a.source,
               "warmup_days": wu, "warmup_bars": bars.height - win.height, **summarize(res, win),
               "nan_rates_raw": nan_rates(full.features)}
    if a.t1_cuts:
        summary["t1_spot_check"] = t1_spot_check(bars, a.tf, a.detectors, k=a.t1_cuts)
    for name, df in (("events", res.events), ("state_updates", res.state_updates), ("features", res.features)):
        df.write_parquet(out / f"{name}.parquet")
    chart_errors: list[str] = []
    summary["charts"] = render_charts(res, bars, a.tf, out / "charts", a.charts, chart_errors) if a.charts else []
    summary["chart_errors"] = chart_errors
    for e in chart_errors:
        print(f"CHART ERROR {e}", file=sys.stderr)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=lambda o: None if isinstance(o, float) and math.isnan(o) else str(o)))
    print(out)
    failed = {n: v["error"] for n, v in summary.get("t1_spot_check", {}).items() if not v["ok"]}
    for n, err in failed.items():
        print(f"T1 FAILED {n}: {err}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
