"""Detector framework: the event record (spec §1), the incremental detector interface, batch runner,
and the known_at-only join helper.

Causality contract (spec §0.2, §1)
- A detector consumes bars in strictly increasing `ts_close` order, one bar per `update` call.
- Everything it emits at a call is stamped `known_at == bar["ts_close"]` of that call. Nothing earlier.
- `Event` is immutable. Mutable state (e.g. an FVG's fill level) is never edited in place: it is an
  append-only log of `StateUpdate` records, each stamped with the bar that revealed it.
- Features and labels join on `known_at` only. `anchor_at` is informational.
"""

from __future__ import annotations

import datetime as dt
import enum
import json
import numbers
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import polars as pl

Bar = Mapping[str, Any]  # one row of the bars layer (tcn_alpha.data.bars schema), keyed by column name
DIRECTIONS = (-1, 0, 1)  # spec: +1/-1. 0 = non-directional event (levels, sessions)


class FrozenDict(dict):
    """Read-only dict (JSON/equality/isinstance(dict) behave as a dict; every mutator raises TypeError).
    Its contents are deep-frozen, so it is shared (not copied) by copy/deepcopy."""

    def _ro(self, *a, **k):
        raise TypeError("FrozenDict is read-only")

    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _ro

    def __deepcopy__(self, memo):
        return self

    def __copy__(self):
        return self

    def __reduce__(self):
        return (FrozenDict, (dict(self),))

    def __hash__(self):  # type: ignore[override]
        return hash(frozenset((k, v) for k, v in self.items()))


class FrozenList(tuple):
    """Tuple that also compares equal to the equivalent list, so freezing a list is transparent to callers."""

    def __eq__(self, other):
        return tuple.__eq__(self, tuple(other) if isinstance(other, list) else other)

    def __ne__(self, other):
        r = self.__eq__(other)
        return r if r is NotImplemented else not r

    __hash__ = tuple.__hash__

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return (FrozenList, (tuple(self),))


_ATOMS = (type(None), bool, str, bytes, numbers.Number, dt.date, dt.time, dt.timedelta, enum.Enum, frozenset)


def freeze(x: Any, path: str = "value") -> Any:
    """Recursively immutable copy: list/tuple -> FrozenList, Mapping -> FrozenDict, scalars unchanged.
    Anything else mutable or unknown (set, ndarray, DataFrame, arbitrary objects) is rejected."""
    if isinstance(x, (FrozenDict, FrozenList)) or isinstance(x, _ATOMS):
        return x
    if isinstance(x, Mapping):
        return FrozenDict({k: freeze(v, f"{path}[{k!r}]") for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return FrozenList(freeze(v, f"{path}[{i}]") for i, v in enumerate(x))
    raise TypeError(f"{path}: {type(x).__name__} is mutable/unsupported in an immutable record; use scalars, lists, dicts")


def _frozen(m: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return freeze(dict(m or {}))


def _aware(t: dt.datetime, name: str) -> None:
    if not isinstance(t, dt.datetime) or t.tzinfo is None:
        raise ValueError(f"{name} must be a timezone-aware datetime (UTC), got {t!r}")


@dataclass(frozen=True)
class Event:
    """Spec §1 event record. Geometry is `price` (point) or `top`/`bottom` (zone)."""

    event_id: str
    type: str
    direction: int
    tf: str
    known_at: dt.datetime  # bar close ts (UTC) at which the event became knowable
    anchor_at: dt.datetime  # bar the event refers to (e.g. pivot bar). NEVER a feature time.
    price: float | None = None
    top: float | None = None
    bottom: float | None = None
    attrs: Mapping[str, Any] = field(default_factory=dict)  # immutable after construction
    # INITIAL state at known_at; evolves via StateUpdate. Viewer-agreed end-of-life keys (use these names):
    # ended_at, or the earliest of swept_at / mitigated_at / invalidated_at / filled_at / broken_at.
    state: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _aware(self.known_at, "known_at")
        _aware(self.anchor_at, "anchor_at")
        if self.known_at < self.anchor_at:
            raise ValueError(f"{self.event_id}: known_at {self.known_at} < anchor_at {self.anchor_at} (T4)")
        if self.direction not in DIRECTIONS:
            raise ValueError(f"{self.event_id}: direction must be in {DIRECTIONS}")
        if self.price is None and (self.top is None or self.bottom is None):
            raise ValueError(f"{self.event_id}: need price, or both top and bottom")
        if self.top is not None and self.bottom is not None and self.top < self.bottom:
            raise ValueError(f"{self.event_id}: top < bottom")
        object.__setattr__(self, "attrs", _frozen(self.attrs))
        object.__setattr__(self, "state", _frozen(self.state))

    def __hash__(self) -> int:
        return hash(self.event_id)


@dataclass(frozen=True)
class StateUpdate:
    """Append-only change to an event's mutable state, revealed by the bar closing at `known_at`."""

    event_id: str
    known_at: dt.datetime
    changes: Mapping[str, Any]

    def __post_init__(self) -> None:
        _aware(self.known_at, "known_at")
        object.__setattr__(self, "changes", _frozen(self.changes))

    def __hash__(self) -> int:
        return hash((self.event_id, self.known_at))


@dataclass(frozen=True)
class Step:
    """Everything a detector produces for ONE bar."""

    events: tuple[Event, ...] = ()
    state_updates: tuple[StateUpdate, ...] = ()
    features: Mapping[str, Any] = field(default_factory=dict)  # per-bar feature values, keyed at this bar's ts_close


class Detector(ABC):
    """Incremental detector. Subclasses implement `_step`; call `update` (never `_step`) from outside.

    Rules for `_step(bar)`: use only `bar` and state accumulated from earlier bars. Stamp every emitted
    event/update with `bar["ts_close"]`. Feature keys must be identical on every call.
    One instance = one series. Build a fresh instance (factory) for each independent run.
    """

    name: str = "detector"

    def __init__(self, tf: str) -> None:
        self.tf = tf
        self._last_ts: dt.datetime | None = None
        self._feature_keys: frozenset[str] | None = None

    @abstractmethod
    def _step(self, bar: Bar) -> Step: ...

    def update(self, bar: Bar) -> Step:
        ts = bar["ts_close"]
        if self._last_ts is not None and ts <= self._last_ts:
            raise ValueError(f"{self.name}: bars must arrive in strictly increasing ts_close ({ts} <= {self._last_ts})")
        self._last_ts = ts
        step = self._step(bar)
        for e in step.events:
            if e.known_at != ts:
                raise ValueError(f"{self.name}: event {e.event_id} known_at {e.known_at} != current bar close {ts}")
        for u in step.state_updates:
            if u.known_at != ts:
                raise ValueError(f"{self.name}: state update for {u.event_id} stamped {u.known_at} != current bar close {ts}")
        keys = frozenset(step.features)
        if self._feature_keys is None:
            self._feature_keys = keys
        elif keys != self._feature_keys:
            raise ValueError(f"{self.name}: feature keys changed at {ts}: new={sorted(keys - self._feature_keys)} "
                             f"missing={sorted(self._feature_keys - keys)} (keys must be identical on every call)")
        # copy: a detector that reuses/keeps its feature dict must not alias what earlier calls returned
        return Step(step.events, step.state_updates, dict(step.features))

    def update_many(self, bars: pl.DataFrame | Iterable[Bar]) -> list[Step]:
        """Feed a chunk of bars in order. Identical to calling `update` per bar."""
        rows = bars.iter_rows(named=True) if isinstance(bars, pl.DataFrame) else bars
        return [self.update(r) for r in rows]


DetectorFactory = Callable[[], Detector]

# ----------------------------------------------------------------------------- batch runner

EVENT_COLUMNS = ("event_id", "type", "direction", "tf", "known_at", "anchor_at", "price", "top", "bottom", "attrs", "state")


def _json(m: Mapping[str, Any]) -> str:
    return json.dumps(dict(m), sort_keys=True, default=str)  # FrozenDict/FrozenList serialize as dict/list


def events_frame(events: Iterable[Event], ts_dtype: pl.DataType | None = None) -> pl.DataFrame:
    """Events as a polars table. `attrs`/`state` are JSON strings (heterogeneous per type)."""
    dtype = ts_dtype or pl.Datetime("us", "UTC")
    rows = [
        {**{c: getattr(e, c) for c in EVENT_COLUMNS if c not in ("attrs", "state")}, "attrs": _json(e.attrs), "state": _json(e.state)}
        for e in events
    ]
    schema = {"event_id": pl.String, "type": pl.String, "direction": pl.Int8, "tf": pl.String, "known_at": dtype,
              "anchor_at": dtype, "price": pl.Float64, "top": pl.Float64, "bottom": pl.Float64,
              "attrs": pl.String, "state": pl.String}
    return pl.DataFrame(rows, schema=schema)


def updates_frame(updates: Iterable[StateUpdate], ts_dtype: pl.DataType | None = None) -> pl.DataFrame:
    dtype = ts_dtype or pl.Datetime("us", "UTC")
    rows = [{"event_id": u.event_id, "known_at": u.known_at, "changes": _json(u.changes)} for u in updates]
    return pl.DataFrame(rows, schema={"event_id": pl.String, "known_at": dtype, "changes": pl.String})


@dataclass
class RunResult:
    events: pl.DataFrame  # one row per event, see EVENT_COLUMNS
    state_updates: pl.DataFrame  # append-only state log: event_id, known_at, changes
    features: pl.DataFrame  # ts_close + one column per feature, one row per input bar
    steps: list[Step]


def run_detector(detector: Detector, bars: pl.DataFrame) -> RunResult:
    """Batch convenience: feed `bars` through `detector` bar by bar (same code path as live)."""
    steps = detector.update_many(bars)
    dtype = bars.schema["ts_close"]
    # infer_schema_length=None: a feature that is None/NaN for a long prefix must not fix the dtype from the first rows
    feats = (pl.DataFrame([{"ts_close": t, **s.features} for t, s in zip(bars["ts_close"], steps)], infer_schema_length=None)
             if steps else pl.DataFrame({"ts_close": []}))
    if steps:
        feats = feats.with_columns(pl.col("ts_close").cast(dtype))
    return RunResult(
        events=events_frame((e for s in steps for e in s.events), dtype),
        state_updates=updates_frame((u for s in steps for u in s.state_updates), dtype),
        features=feats,
        steps=steps,
    )


# ----------------------------------------------------------------------------- joins

def join_known_at(left: pl.DataFrame, events: pl.DataFrame, *, time_col: str = "ts_close", how: str = "asof") -> pl.DataFrame:
    """Join events onto bars/rows using `known_at` ONLY (never `anchor_at`).

    how="asof":  each row gets the latest event with known_at <= row time (a "last event" feature).
    how="exact": each row gets the events whose known_at == row time (rows duplicate if several).
    `anchor_at` is dropped from the result so it cannot leak in as a feature time.
    """
    if time_col == "anchor_at":
        raise ValueError("anchor_at is never a feature time; join on known_at")
    right = events.drop("anchor_at", strict=False).sort(["known_at", "event_id"] if "event_id" in events.columns else "known_at")
    if how == "asof":  # ties on known_at resolve to the greatest event_id; the caller's row order is preserved
        ordered = left.with_row_index("__ord").sort(time_col, "__ord")
        j = ordered.join_asof(right, left_on=time_col, right_on="known_at", strategy="backward", coalesce=False)
        return j.sort("__ord").drop("__ord")
    if how == "exact":
        return left.join(right, left_on=time_col, right_on="known_at", how="left", maintain_order="left", coalesce=False)
    raise ValueError(how)
