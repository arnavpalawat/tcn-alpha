"""Normalise a spec §1 event DataFrame into drawable items (no dependency on tcn_alpha.smc).

Columns: event_id, type, direction, tf, known_at, anchor_at, price | top/bottom, attrs, state.
`attrs` / `state` may be Struct columns, dicts or JSON strings.

Timing contract: an item is drawn from `known_at`. `anchor_at` is only used for the optional
confirmation-lag connector. An end-of-life time comes from state["ended_at"], else the earliest of
the *_at keys in END_KEYS. No end time means "still alive at the end of the chart".

`event.state` is the INITIAL state only. Later changes arrive as an append-only `state_updates` frame
(event_id, known_at, changes: JSON string / dict / struct). `parse_events(..., state_updates=, as_of=)`
folds, per event in known_at order, only updates with known_at <= as_of (the chart end), so nothing
from after the chart is visible. An update stamped before its event's known_at is a look-ahead error.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from typing import Any

import polars as pl

UTC = dt.timezone.utc
REQUIRED = ("event_id", "type", "direction", "known_at", "anchor_at")
END_KEYS = ("ended_at", "swept_at", "mitigated_at", "invalidated_at", "filled_at", "broken_at")
LEVEL_TYPES = frozenset({
    "level", "pdh", "pdl", "pwh", "pwl", "pmh", "pml", "eqh", "eql", "bsl", "ssl",
    "session_high", "session_low", "round_number",
})


def to_utc(x: Any) -> dt.datetime:
    """datetime / date / ISO string -> aware UTC datetime. Naive values are taken as UTC."""
    if isinstance(x, str):
        x = dt.datetime.fromisoformat(x)
    elif isinstance(x, dt.date) and not isinstance(x, dt.datetime):
        x = dt.datetime(x.year, x.month, x.day)
    return x.replace(tzinfo=UTC) if x.tzinfo is None else x.astimezone(UTC)


def _as_dict(v: Any) -> dict:
    if v is None:
        return {}
    if isinstance(v, dict):
        return v
    if isinstance(v, str):
        return json.loads(v) if v.strip() else {}
    raise TypeError(f"attrs/state must be a struct, dict or JSON string, got {type(v).__name__}")


@dataclass(frozen=True)
class Item:
    event_id: str
    type: str
    kind: str  # "point" | "level" | "zone"
    direction: int  # +1 / -1 / 0
    tf: str | None
    known_at: dt.datetime
    anchor_at: dt.datetime
    price: float | None
    top: float | None
    bottom: float | None
    ended_at: dt.datetime | None
    attrs: dict
    state: dict
    born_ended: bool = False  # zone whose initial state already ended at/before known_at (causal replay)


def end_key(state: dict) -> str | None:
    """Name of the state key that determines the end time (mirrors `_end_time`)."""
    if state.get("ended_at") is not None:
        return "ended_at"
    ends = [(to_utc(state[k]), k) for k in END_KEYS if state.get(k) is not None]
    return min(ends)[1] if ends else None


def _end_time(state: dict) -> dt.datetime | None:
    if state.get("ended_at") is not None:
        return to_utc(state["ended_at"])
    ends = [to_utc(state[k]) for k in END_KEYS if state.get(k) is not None]
    return min(ends) if ends else None


UPDATE_REQUIRED = ("event_id", "known_at", "changes")


def _group_updates(events: pl.DataFrame, updates: pl.DataFrame, as_of: dt.datetime | None) -> dict[str, list[dict]]:
    """event_id -> changes dicts with known_at <= as_of, in known_at order (stable for ties)."""
    missing = [c for c in UPDATE_REQUIRED if c not in updates.columns]
    if missing:
        raise ValueError(f"state_updates missing columns: {missing}")
    born = {str(r["event_id"]): to_utc(r["known_at"]) for r in events.iter_rows(named=True)}
    rows = []
    for i, r in enumerate(updates.iter_rows(named=True)):
        eid, at = str(r["event_id"]), to_utc(r["known_at"])
        if eid not in born:
            raise ValueError(f"state update for unknown event {eid}")
        if at < born[eid]:
            raise ValueError(f"{eid}: state update known_at {at} precedes event known_at {born[eid]} (look-ahead)")
        ch = _as_dict(r["changes"])
        upd_end = _end_time(ch)
        if upd_end is not None and upd_end < at:
            raise ValueError(f"{eid}: state update known_at {at} reports an end {upd_end} before itself (look-ahead)")
        if as_of is None or at <= as_of:
            rows.append((at, i, eid, ch))
    out: dict[str, list[dict]] = {}
    for _, _, eid, ch in sorted(rows, key=lambda x: (x[0], x[1])):
        out.setdefault(eid, []).append(ch)
    return out


def parse_events(events: pl.DataFrame, level_types: frozenset[str] = LEVEL_TYPES, *,
                 state_updates: pl.DataFrame | None = None, as_of: Any = None) -> list[Item]:
    missing = [c for c in REQUIRED if c not in events.columns]
    if missing:
        raise ValueError(f"events missing columns: {missing}")
    folded = (_group_updates(events, state_updates, None if as_of is None else to_utc(as_of))
              if state_updates is not None and state_updates.height else {})
    items = []
    for r in events.iter_rows(named=True):
        known, anchor = to_utc(r["known_at"]), to_utc(r["anchor_at"])
        if known < anchor:
            raise ValueError(f"{r['event_id']}: known_at {known} precedes anchor_at {anchor} (look-ahead)")
        state, attrs = _as_dict(r.get("state")), _as_dict(r.get("attrs"))
        for ch in folded.get(str(r["event_id"]), ()):
            state = {**state, **ch}
        end = _end_time(state)
        top, bottom, price = r.get("top"), r.get("bottom"), r.get("price")
        is_zone = top is not None and bottom is not None
        born_ended = end is not None and end < known
        if born_ended and not is_zone:
            raise ValueError(f"{r['event_id']}: ended_at {end} precedes known_at {known}")
        if end is not None and end < anchor:
            raise ValueError(f"{r['event_id']}: ended_at {end} precedes anchor_at {anchor}")
        if is_zone:
            kind = "zone"
        elif price is None:
            raise ValueError(f"{r['event_id']}: needs price or top/bottom")
        else:
            kind = "level" if (str(r["type"]).lower() in level_types or end is not None) else "point"
        items.append(Item(str(r["event_id"]), str(r["type"]), kind, int(r["direction"] or 0), r.get("tf"),
                          known, anchor, price, top, bottom, end, attrs, state, born_ended))
    return items
