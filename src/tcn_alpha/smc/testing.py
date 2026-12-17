"""Reusable detector test harness (spec §6 T1, T4, T5) and bar fixtures in the real bars schema.

One line per detector, in tests/smc/test_<name>.py:

    from tcn_alpha.smc.testing import assert_detector_contract, random_bars
    def test_contract(): assert_detector_contract(lambda: MyDetector("M5"))

Pass `bars=` (a frame that makes the detector fire) if the default random walk produces no events.
"""

from __future__ import annotations

import dataclasses
import inspect
import datetime as dt
import math
import random
from collections.abc import Iterable, Sequence

import polars as pl

from tcn_alpha.smc.core import DetectorFactory, Event, StateUpdate, join_known_at, run_detector

UTC = dt.timezone.utc
T0 = dt.datetime(2024, 1, 2, 0, 5, tzinfo=UTC)  # a Tuesday


# ----------------------------------------------------------------------------- fixtures

def make_bars(ohlc: Sequence[tuple[float, float, float, float]], *, start: dt.datetime = T0, minutes: int = 5,
              spread: float | Sequence[float] = 0.0001) -> pl.DataFrame:
    """Bars in the real tcn_alpha.data.bars schema from MID (o, h, l, c) tuples. ts_close = start + i*minutes.
    bid/ask = mid -/+ spread/2 (spread may be a per-bar sequence). Gaps between bars are allowed by
    construction elsewhere; here bars are contiguous."""
    spreads = [spread] * len(ohlc) if isinstance(spread, (int, float)) else list(spread)
    rows = []
    for i, ((o, h, l, c), s) in enumerate(zip(ohlc, spreads)):
        close = start + dt.timedelta(minutes=minutes * i)
        row = {"ts_close": close, "ts_open": close - dt.timedelta(minutes=minutes),
               "mid_o": o, "mid_h": h, "mid_l": l, "mid_c": c}
        for side, sign in (("bid", -1), ("ask", 1)):
            for k, v in zip("ohlc", (o, h, l, c)):
                row[f"{side}_{k}"] = v + sign * s / 2
        row.update(spread_o=s, spread_c=s, spread_mean=s, spread_max=s, volume=1, n_s5=60 * minutes // 5, has_flagged=False)
        rows.append(row)
    ts = pl.Datetime("us", "UTC")
    return pl.DataFrame(rows).with_columns(pl.col("ts_close").cast(ts), pl.col("ts_open").cast(ts))


def random_bars(n: int = 400, seed: int = 0, *, sigma: float = 0.0004, spread: float = 0.0001, **kw) -> pl.DataFrame:
    """Deterministic random-walk bars with occasional large-bodied bars (so impulse detectors fire)."""
    rng = random.Random(seed)
    p, ohlc = 1.10, []
    for _ in range(n):
        big = 4.0 if rng.random() < 0.08 else 1.0
        o = p
        c = o + rng.gauss(0, sigma) * big
        h = max(o, c) + abs(rng.gauss(0, sigma / 3))
        l = min(o, c) - abs(rng.gauss(0, sigma / 3))
        ohlc.append((o, h, l, c))
        p = c
    spreads = [spread * (1 + 3 * (rng.random() < 0.05)) for _ in range(n)]
    return make_bars(ohlc, spread=spreads, **kw)


# ----------------------------------------------------------------------------- helpers

def _norm(x):
    """Comparable, NaN-safe, order-stable form of events/updates/feature dicts."""
    if isinstance(x, (Event, StateUpdate)):
        return _norm({f.name: getattr(x, f.name) for f in dataclasses.fields(x)})
    if isinstance(x, dict) or hasattr(x, "items"):
        return tuple(sorted((k, _norm(v)) for k, v in x.items()))
    if isinstance(x, float) and math.isnan(x):
        return "NaN"
    return x


def _make(factory, bars: pl.DataFrame):
    """Factories take no required argument, or one (the frame about to be run) for detectors that are handed
    the series up front (precomputed/whole-series designs, which is exactly what T1 must catch)."""
    required = [p for p in inspect.signature(factory).parameters.values() if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    return factory(bars) if required else factory()


def _run(factory, bars: pl.DataFrame):
    return run_detector(_make(factory, bars), bars).steps


# ----------------------------------------------------------------------------- T1

def check_t1(factory: DetectorFactory, bars: pl.DataFrame, n_trials: int = 20, seed: int = 0) -> None:
    """T1 truncation equivalence. For random cut points t, the run on bars[:t] must reproduce EXACTLY
    what the full run had emitted (events, state updates, features) through bar t-1. A detector that
    peeks at a later bar, or normalises with whole-series statistics, differs on at least one cut."""
    full = _run(factory, bars)
    n = bars.height
    rng = random.Random(seed)
    cuts = sorted({*(rng.randint(1, n) for _ in range(n_trials)), 1, n})
    for t in cuts:
        part = _run(factory, bars.head(t))
        for i in range(t):
            a, b = full[i], part[i]
            for what, x, y in (("events", a.events, b.events), ("state_updates", a.state_updates, b.state_updates),
                               ("features", a.features, b.features)):
                if _norm_seq(x) != _norm_seq(y):
                    raise AssertionError(
                        f"T1 violated: output at bar {i} (ts_close {bars['ts_close'][i]}) differs between the full run "
                        f"and the run truncated at {t} bars [{what}]: full={x!r} truncated={y!r}")


def _norm_seq(x):
    return tuple(_norm(i) for i in x) if isinstance(x, tuple) else _norm(x)


# ----------------------------------------------------------------------------- T4

def check_t4(factory: DetectorFactory, bars: pl.DataFrame, require_events: bool = True) -> None:
    """T4: known_at >= anchor_at, known_at is a real bar close, and joins use known_at only."""
    res = run_detector(_make(factory, bars), bars)
    ev = res.events
    if require_events and ev.height == 0:
        raise AssertionError("T4: detector emitted no events on these bars; pass bars= that trigger it")
    closes = set(bars["ts_close"].to_list())
    for e in (e for s in res.steps for e in s.events):
        assert e.known_at >= e.anchor_at, f"T4: {e.event_id} known_at < anchor_at"
        assert e.known_at in closes, f"T4: {e.event_id} known_at is not a bar close"
    joined = join_known_at(bars.select("ts_close"), ev, how="asof").drop_nulls("known_at")
    assert (joined["known_at"] <= joined["ts_close"]).all(), "T4: asof join produced an event from the future"
    assert "anchor_at" not in joined.columns, "T4: join leaked anchor_at"
    exact = join_known_at(bars.select("ts_close"), ev, how="exact").drop_nulls("known_at")
    assert (exact["known_at"] == exact["ts_close"]).all()
    try:
        join_known_at(bars.select("ts_close").rename({"ts_close": "anchor_at"}), ev, time_col="anchor_at")
    except ValueError:
        pass
    else:
        raise AssertionError("T4: join on anchor_at must be refused")


# ----------------------------------------------------------------------------- T5

def check_t5(factory: DetectorFactory, bars: pl.DataFrame, require_events: bool = True) -> None:
    """T5 append-only + immutability. Definition:
    - Events are immutable: field assignment and attrs/state mutation raise.
    - Registry is append-only: replaying bar by bar, every event emitted earlier is still identical
      (snapshot compare) after every later bar; event_ids are unique; nothing is re-emitted or removed.
    - Mutable state changes only through StateUpdate records, each (a) targeting an already-emitted
      event, (b) stamped with the bar that revealed it (known_at == that bar's ts_close, hence <= now),
      (c) known_at >= the event's known_at. State at time t = initial state folded over updates with
      known_at <= t; folding is deterministic and never touches the Event object."""
    det = _make(factory, bars)
    emitted: dict[str, Event] = {}
    snapshots: dict[str, object] = {}
    for bar in bars.iter_rows(named=True):
        now = bar["ts_close"]
        step = det.update(bar)
        for e in step.events:
            assert e.event_id not in emitted, f"T5: event_id {e.event_id} emitted twice"
            assert e.known_at == now
            emitted[e.event_id] = e
            snapshots[e.event_id] = _norm(e)
        for u in step.state_updates:
            assert u.event_id in emitted, f"T5: state update for unknown event {u.event_id}"
            assert u.known_at == now and u.known_at >= emitted[u.event_id].known_at, "T5: state update not stamped at current bar"
        for eid, e in emitted.items():
            assert _norm(e) == snapshots[eid], f"T5: event {eid} changed after emission"
    if require_events and not emitted:
        raise AssertionError("T5: detector emitted no events on these bars; pass bars= that trigger it")
    for e in emitted.values():
        for fn in (lambda: setattr(e, "state", {}), lambda: setattr(e, "known_at", e.known_at),
                   lambda: _setitem(e.attrs), lambda: _setitem(e.state)):
            try:
                fn()
            except (dataclasses.FrozenInstanceError, TypeError):
                continue
            raise AssertionError(f"T5: event {e.event_id} is mutable")
        break


def _setitem(m) -> None:
    m["_x"] = 1


def fold_state(event: Event, updates: Iterable[StateUpdate], as_of: dt.datetime) -> dict:
    """State of `event` as known at `as_of`: initial state + updates with known_at <= as_of, in order."""
    s = dict(event.state)
    for u in sorted((u for u in updates if u.event_id == event.event_id and u.known_at <= as_of), key=lambda u: u.known_at):
        s.update(u.changes)
    return s


def assert_detector_contract(factory: DetectorFactory, bars: pl.DataFrame | None = None, *, n_trials: int = 20,
                             require_events: bool = True) -> None:
    """The one-liner: T1 + T4 + T5 on `bars` (default: 400 deterministic random-walk bars)."""
    bars = random_bars() if bars is None else bars
    check_t1(factory, bars, n_trials)
    check_t4(factory, bars, require_events)
    check_t5(factory, bars, require_events)
