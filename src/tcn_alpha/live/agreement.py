"""L.3 signal agreement: what the live engine saw on a UTC day vs what the backtest would see for that day.

Invariant (roadmap L.1/L.3): live bars, events, state updates and features are IDENTICAL to batch
(`bars.make_bars` + `smc.core.run_detector`) on the same candles. After a trading day the day's candles are
re-downloaded from OANDA into raw/candles history (the CALLER does this before `check_day`; nothing here
touches the network) and rebuilt in batch; `compare` then diffs that reference against the live recording.

A mismatch means one of:
- OANDA revised candles after the fact (reference bar values differ from what was polled live), or
- the live poller missed or duplicated candles (bars/features only on one side, or value differences), or
- a live/batch code-path divergence (a bug: the by-construction guarantee in live/stream.py was broken).

Floats are compared EXACTLY (NaN and None are treated as the same "missing" value, as in the stream tests).

Layout (all under `<root>/drift/<INSTRUMENT>/<YYYY-MM-DD>/`, UTC date of ts_close / known_at):
    bars_<tf>.parquet      all bar columns, key ts_close
    events_<tf>.parquet    events_frame rows + `detector`, key (detector, event_id)
    updates_<tf>.parquet   updates_frame rows + `detector`, key (detector, event_id, known_at, changes)
    features_<tf>.parquet  ts_close + `<detector>.<feature>` columns, key ts_close
"""

from __future__ import annotations

import datetime as dt
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import polars as pl

from tcn_alpha.data import bars as bars_mod
from tcn_alpha.data import candles
from tcn_alpha.live.stream import LiveBar
from tcn_alpha.smc.core import Event, StateUpdate, events_frame, run_detector, updates_frame
from tcn_alpha.smc.suite import DETECTORS

UTC = dt.timezone.utc
KINDS = ("bars_only_live", "bars_only_ref", "bar_mismatches", "events_only_live", "events_only_ref",
         "event_mismatches", "updates_only_live", "updates_only_ref", "feature_mismatches")
FRAMES = ("bars", "events", "updates", "features")
_KEYS = {"bars": ["ts_close"], "features": ["ts_close"], "events": ["detector", "event_id"],
         "updates": ["detector", "event_id", "known_at", "changes"]}
_SORT = {"bars": "ts_close", "features": "ts_close", "events": "known_at", "updates": "known_at"}
MAX_SAMPLES = 5


def day_dir(root: Path, instrument: str, day: dt.date) -> Path:
    return Path(root) / "drift" / instrument / day.isoformat()


def _path(root: Path, instrument: str, day: dt.date, frame: str, tf: str) -> Path:
    return day_dir(root, instrument, day) / f"{frame}_{tf}.parquet"


def _write_atomic(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.write_parquet(tmp)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- live recording

class LiveRecorder:
    """Buffers `LiveBar`s (use it as the `on_bar` callback) and writes per-day, per-tf parquet files.

    `flush()` merges buffers into any existing file and deduplicates on the keys above, so flushing twice (or
    re-recording the same bar) never duplicates rows; the latest recorded row wins. Writes are atomic."""

    def __init__(self, root: Path, instrument: str) -> None:
        self.root, self.instrument = Path(root), instrument
        self._bars: dict[tuple[dt.date, str], list[Mapping[str, Any]]] = {}
        self._feats: dict[tuple[dt.date, str], list[dict[str, Any]]] = {}
        self._events: dict[tuple[dt.date, str], list[tuple[str, Event]]] = {}
        self._updates: dict[tuple[dt.date, str], list[tuple[str, StateUpdate]]] = {}

    def record(self, lb: LiveBar) -> None:
        ts = lb.bar["ts_close"]
        k = (ts.astimezone(UTC).date(), lb.tf)
        self._bars.setdefault(k, []).append(dict(lb.bar))
        feats: dict[str, Any] = {"ts_close": ts}
        for name, step in lb.steps.items():
            feats.update({f"{name}.{c}": v for c, v in step.features.items()})
            self._events.setdefault(k, []).extend((name, e) for e in step.events)
            self._updates.setdefault(k, []).extend((name, u) for u in step.state_updates)
        self._feats.setdefault(k, []).append(feats)

    __call__ = record

    def _frames(self, k: tuple[dt.date, str]) -> dict[str, pl.DataFrame]:
        def tagged(pairs, build):
            parts = [build([x for n2, x in pairs if n2 == n]).with_columns(pl.lit(n).alias("detector"))
                     for n in dict.fromkeys(n for n, _ in pairs)]
            return pl.concat(parts) if parts else build([]).with_columns(pl.lit(None, pl.String).alias("detector"))

        return {
            "bars": pl.DataFrame(self._bars.get(k, []), infer_schema_length=None),
            "events": tagged(self._events.get(k, []), events_frame),
            "updates": tagged(self._updates.get(k, []), updates_frame),
            "features": pl.DataFrame(self._feats.get(k, []), infer_schema_length=None),
        }

    def flush(self) -> list[Path]:
        """Write every buffered (day, tf); returns the files written. Buffers are cleared afterwards."""
        written: list[Path] = []
        keys = set(self._bars) | set(self._feats) | set(self._events) | set(self._updates)
        for k in sorted(keys):
            day, tf = k
            for frame, new in self._frames(k).items():
                path = _path(self.root, self.instrument, day, frame, tf)
                if frame in ("bars", "features") and new.height == 0:
                    continue
                if path.exists():
                    new = pl.concat([pl.read_parquet(path), new], how="diagonal_relaxed")
                new = new.unique(subset=_KEYS[frame], keep="last", maintain_order=True).sort(_SORT[frame], maintain_order=True)
                _write_atomic(new, path)
                written.append(path)
        self._bars, self._feats, self._events, self._updates = {}, {}, {}, {}
        return written


def read_live(root: Path, instrument: str, day: dt.date, tf: str) -> dict[str, pl.DataFrame]:
    """The recorded live frames for (day, tf); a missing file is an empty frame (reported as only-ref)."""
    out = {}
    for frame in FRAMES:
        p = _path(root, instrument, day, frame, tf)
        out[frame] = pl.read_parquet(p) if p.exists() else pl.DataFrame()
    return out


# ----------------------------------------------------------------------------- batch reference

def batch_reference(s5: pl.DataFrame, tf: str, names: Sequence[str], day: dt.date, warmup_bars: int = 0) -> dict[str, pl.DataFrame]:
    """The four frames the backtest would produce for `day` (UTC) from candles covering [day - warmup .. day end].

    Bars and detectors run over ALL candles given (detector state depends on history), then rows are cut to
    ts_close / known_at in [day 00:00, day+1 00:00). `warmup_bars` only bounds how many pre-day bars may be kept
    out of the run: the whole history passed in is used, but if more than `warmup_bars` pre-day bars exist the
    earliest are dropped (0 = keep everything the caller supplied)."""
    lo = dt.datetime(day.year, day.month, day.day, tzinfo=UTC)
    hi = lo + dt.timedelta(days=1)
    allbars = bars_mod.make_bars(s5, tf)
    if warmup_bars > 0:
        pre = allbars.filter(pl.col("ts_close") < lo)
        if pre.height > warmup_bars:
            allbars = allbars.filter(pl.col("ts_close") >= pre["ts_close"][pre.height - warmup_bars])
    inday = (pl.col("ts_close") >= lo) & (pl.col("ts_close") < hi)
    evs, ups, feats = [], [], None
    for n in names:
        r = run_detector(DETECTORS[n](tf), allbars)
        evs.append(r.events.with_columns(pl.lit(n).alias("detector")))
        ups.append(r.state_updates.with_columns(pl.lit(n).alias("detector")))
        if r.features.height:
            f = r.features.rename({c: f"{n}.{c}" for c in r.features.columns if c != "ts_close"})
            feats = f if feats is None else feats.join(f, on="ts_close", how="full", coalesce=True)
    known = (pl.col("known_at") >= lo) & (pl.col("known_at") < hi)
    empty_e = events_frame([]).with_columns(pl.lit(None, pl.String).alias("detector"))
    empty_u = updates_frame([]).with_columns(pl.lit(None, pl.String).alias("detector"))
    return {
        "bars": allbars.filter(inday),
        "events": (pl.concat(evs) if evs else empty_e).filter(known),
        "updates": (pl.concat(ups) if ups else empty_u).filter(known),
        "features": feats.filter(inday) if feats is not None else pl.DataFrame(),
    }


# ----------------------------------------------------------------------------- comparison

def _norm(x: Any) -> Any:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


def _rows(df: pl.DataFrame, key: Callable[[Mapping[str, Any]], Any]) -> dict[Any, dict[str, Any]]:
    return {} if df.height == 0 else {key(r): r for r in df.iter_rows(named=True)}


def _ts(x: Any) -> dt.datetime | None:
    return x if isinstance(x, dt.datetime) else None


@dataclass(frozen=True)
class AgreementReport:
    """Diff of one (day, tf). `counts`/`samples` are keyed by KINDS and exclude warming rows; `warming` holds
    the counts of differences stamped before `warmup_ok_from` (live engine started mid-history): reported, not failing.
    Samples are `(time, detail...)` tuples, at most MAX_SAMPLES per kind."""

    counts: Mapping[str, int] = field(default_factory=lambda: {k: 0 for k in KINDS})
    samples: Mapping[str, tuple] = field(default_factory=lambda: {k: () for k in KINDS})
    warming: Mapping[str, int] = field(default_factory=lambda: {k: 0 for k in KINDS})

    @property
    def ok(self) -> bool:
        return not any(self.counts.values())

    @property
    def warming_total(self) -> int:
        return sum(self.warming.values())


def compare(live: Mapping[str, pl.DataFrame], ref: Mapping[str, pl.DataFrame], warmup_ok_from: dt.datetime | None = None) -> AgreementReport:
    """Exact diff of live vs reference frames (same dict shape as `read_live` / `batch_reference`)."""
    found: dict[str, list[tuple]] = {k: [] for k in KINDS}

    def diff_values(kind: str, t: Any, a: Mapping[str, Any], b: Mapping[str, Any], skip: Sequence[str] = ()) -> None:
        for c in dict.fromkeys([*a, *b]):
            if c in skip:
                continue
            x, y = _norm(a.get(c)), _norm(b.get(c))
            if x != y:
                found[kind].append((t, c, a.get(c), b.get(c)))

    def two_sided(frame: str, key: Callable, only_live: str, only_ref: str, mismatch: str | None, time: Callable) -> None:
        lr, rr = _rows(live[frame], key), _rows(ref[frame], key)
        found[only_live] += [(time(lr[k]), k) for k in lr.keys() - rr.keys()]
        found[only_ref] += [(time(rr[k]), k) for k in rr.keys() - lr.keys()]
        if mismatch:
            for k in lr.keys() & rr.keys():
                diff_values(mismatch, time(lr[k]), lr[k], rr[k], skip=("ts_close",) if frame in ("bars", "features") else ())

    ts_close = lambda r: r["ts_close"]
    known_at = lambda r: r["known_at"]
    two_sided("bars", ts_close, "bars_only_live", "bars_only_ref", "bar_mismatches", ts_close)
    # events: identity is (detector, event_id, type, known_at); same identity with other fields differing is a mismatch
    two_sided("events", lambda r: (r["detector"], r["event_id"], r["type"], r["known_at"]), "events_only_live",
              "events_only_ref", "event_mismatches", known_at)
    two_sided("updates", lambda r: (r["detector"], r["event_id"], r["known_at"], r["changes"]), "updates_only_live",
              "updates_only_ref", None, known_at)
    # features: a missing row on either side already shows as a bar diff; here only rows present on both are compared
    lf, rf = _rows(live["features"], ts_close), _rows(ref["features"], ts_close)
    for k in lf.keys() & rf.keys():
        diff_values("feature_mismatches", k, lf[k], rf[k], skip=("ts_close",))

    counts, samples, warming = {}, {}, {}
    for kind in KINDS:
        hot = [d for d in found[kind] if not (warmup_ok_from is not None and _ts(d[0]) is not None and d[0] < warmup_ok_from)]
        counts[kind], warming[kind] = len(hot), len(found[kind]) - len(hot)
        samples[kind] = tuple(sorted(hot, key=lambda d: (str(d[0]), str(d[1:])))[:MAX_SAMPLES])
    return AgreementReport(counts, samples, warming)


def check_day(root: Path, instrument: str, day: dt.date, tfs: Sequence[str], names: Sequence[str], warmup_days: int = 5,
              s5_loader: Callable[[dt.date, dt.date], pl.DataFrame] | None = None,
              warmup_ok_from: dt.datetime | None = None) -> dict[str, AgreementReport]:
    """Compare the live recording of `day` with a batch rebuild from candles in [day - warmup_days, day + 1).

    PRECONDITION (caller's job): the day's S5 candles were re-downloaded into raw/candles AFTER the day closed,
    so the reference reflects OANDA's final history. Default loader reads `candles.load(root, instrument, "S5", ...)`;
    inject `s5_loader(lo_date, hi_date)` to supply candles otherwise (tests use this; no network here)."""
    lo, hi = day - dt.timedelta(days=warmup_days), day + dt.timedelta(days=1)
    s5 = s5_loader(lo, hi) if s5_loader else candles.load(Path(root), instrument, "S5", lo, hi)
    return {tf: compare(read_live(root, instrument, day, tf), batch_reference(s5, tf, names, day, 0), warmup_ok_from) for tf in tfs}
