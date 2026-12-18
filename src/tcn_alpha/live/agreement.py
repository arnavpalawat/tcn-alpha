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
