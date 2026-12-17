"""Reusable detector test harness (spec §6 T1, T4, T5) and bar fixtures in the real bars schema.

One line per detector, in tests/smc/test_<name>.py:

    from tcn_alpha.smc.testing import assert_detector_contract, random_bars
    def test_contract(): assert_detector_contract(lambda: MyDetector("M5"))

Pass `bars=` (a frame that makes the detector fire) if the default random walk produces no events.
"""

from __future__ import annotations

import collections
import copy
import dataclasses
import datetime as dt
import inspect
import json
import math
import numbers
import random
import types
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import polars as pl

from tcn_alpha.smc.core import DetectorFactory, Event, FrozenDict, StateUpdate, join_known_at, run_detector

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
# T1 = three independent checks (cost for a 400-bar fixture: ~(2 + n_trials + <=100 edge cuts) detector runs on
# average n/2 bars, plus <=400 deepcopies of the detector state; measured per detector in tests/smc/test_testing.py):
#   1. determinism: a second fresh full run is identical (catches class/module-level shared state).
#   2. truncation: runs on bars[:t] reproduce the full run through t-1, for random cuts PLUS structural edges
#      (each distinct event known_at and the bar before it, FX-day rollover / session opens / UTC midnight, bars
#      after a time gap). Edge cuts are capped (`max_edge_cuts`, evenly spaced per kind; scaled by 800/n beyond 800 bars) to bound runtime.
#   3. fork (dense): at (up to `max_fork_points`, default every bar of a <=400-bar series) bar i, deep-copy the detector
#      state from just before bar i, replace every data container reachable from it (DataFrame / Series / ndarray /
#      float list of series length) by a copy whose rows AFTER i are wildly perturbed, re-feed the real bar i and
#      assert the copy's output at i is identical to the original's; then feed perturbed bars i+1, i+2 to the copy and
#      assert nothing already returned by the original changed (aliasing). A detector that reads future rows through a
#      held / closed-over frame cannot match, at any bar, with any rate. Blind spots: future data baked into a
#      non-numeric/derived structure at construction (only the truncation check sees that), and globals read by
#      functions (only the determinism check sees mutation of them).

_EDGE_ZONES = (("America/New_York", 8 * 60), ("America/New_York", 17 * 60), ("Europe/London", 8 * 60), ("Europe/London", 16 * 60),
               ("Asia/Tokyo", 9 * 60), ("UTC", 0))


def _edge_cuts(bars: pl.DataFrame, full, max_edge_cuts: int | None) -> set[int]:
    """Cut sizes t (bars kept) at structural edges: both sides of each distinct event known_at, FX-day closes (17:00 NY) and
    session opens, and the bar after every time gap."""
    n, ts = bars.height, bars["ts_close"]
    kinds: dict[str, list[int]] = {}
    pos = {t: i for i, t in enumerate(ts.to_list())}
    kinds["events"] = sorted({pos[e.known_at] for s in full for e in (*s.events, *s.state_updates) if e.known_at in pos})
    for tz, minute in _EDGE_ZONES:
        loc = ts.dt.convert_time_zone(tz)
        mod = loc.dt.hour().cast(pl.Int32) * 60 + loc.dt.minute().cast(pl.Int32)
        new_day = loc.dt.date() != loc.dt.date().shift(1)
        hit = ((mod >= minute) & ((mod.shift(1) < minute) | new_day)) | (mod == minute)
        kinds[f"{tz}@{minute}"] = [i for i, h in enumerate(hit.to_list()) if h]
    gaps = ts.diff().dt.total_microseconds()
    med = gaps.drop_nulls().median() if n > 2 else None
    kinds["gaps"] = [i for i, g in enumerate(gaps.to_list()) if g is not None and med and g > 1.5 * med]
    cuts: set[int] = set()
    if max_edge_cuts is not None:  # each cut costs a run of up to n bars: shrink the cap on long series (bounded work)
        max_edge_cuts = max(int(max_edge_cuts * min(1.0, 800 / n)), 24)
    budget = None if max_edge_cuts is None else max(max_edge_cuts - 6 * (len(kinds) - 1), 8)
    for k, idx in kinds.items():
        keep = sorted({c for i in idx for c in (i, i + 1) if 1 <= c <= n})  # bar i excluded / included
        cap = budget if k == "events" else (None if max_edge_cuts is None else 6)
        if cap is not None and len(keep) > cap:
            keep = [keep[round(j * (len(keep) - 1) / max(cap - 1, 1))] for j in range(cap)]
        cuts.update(keep)
    return cuts


def _snap(step) -> str:
    """Deep, order-stable text snapshot of one Step: detects later in-place mutation of anything it returned."""
    return json.dumps([_norm_seq(step.events), _norm_seq(step.state_updates), _norm(step.features)], default=str)


def _diff(a, b) -> str | None:
    for what in ("events", "state_updates", "features"):
        if _norm_seq(getattr(a, what)) != _norm_seq(getattr(b, what)):
            return f"{what}: {getattr(a, what)!r} vs {getattr(b, what)!r}"
    return None


def _perturb_frame(f: pl.DataFrame, i: int, ts_i, n: int) -> pl.DataFrame:
    """Copy of `f` with every numeric/bool column wildly changed on rows AFTER bar i (by ts_close, else by position)."""
    if "ts_close" in f.columns:
        after = pl.col("ts_close") > ts_i
    elif f.height == n:
        after = pl.int_range(pl.len()) > i
    else:
        return f
    ex = []
    for c, d in f.schema.items():
        new = pl.col(c) * 1.5 + 0.37 if d.is_float() else pl.col(c) + 1013 if d.is_integer() else ~pl.col(c) if d == pl.Boolean else None
        if new is not None and c != "ts_close":
            ex.append(pl.when(after).then(new).otherwise(pl.col(c)).alias(c))
    return f.with_columns(ex)


def _perturbed_twin(o, i: int, ts_i, n: int):
    """Perturbed replacement for a data container holding series data, or None if `o` is not one."""
    if isinstance(o, pl.DataFrame):
        return _perturb_frame(o, i, ts_i, n)
    if isinstance(o, pl.Series) and len(o) == n:
        return _perturb_frame(o.to_frame("v"), i, ts_i, n)["v"].alias(o.name)
    if isinstance(o, np.ndarray) and o.shape[:1] == (n,) and o.dtype.kind == "f":
        out = o.copy()
        out[i + 1:] = out[i + 1:] * 1.5 + 0.37
        return out
    if isinstance(o, list) and len(o) == n and n > 0 and all(type(x) is float for x in o):
        return o[: i + 1] + [x * 1.5 + 0.37 for x in o[i + 1:]]
    return None


def _data_containers(root) -> list:
    """Every DataFrame/Series/ndarray/float-list reachable from `root` through attributes, containers and closures."""
    seen: set[int] = set()
    stack, found = [root], []
    leaf = (str, bytes, numbers.Number, type(None), type, dt.date, dt.timedelta, Event, StateUpdate)
    while stack:
        o = stack.pop()
        if id(o) in seen or isinstance(o, leaf):
            continue
        seen.add(id(o))
        if isinstance(o, (pl.DataFrame, pl.Series, np.ndarray)):
            found.append(o)
            continue
        if isinstance(o, list):
            found.append(o)
        if isinstance(o, Mapping):
            stack.extend(o.values())
        elif isinstance(o, (list, tuple, set, frozenset, collections.deque)):
            stack.extend(o)
        elif isinstance(o, types.MethodType):
            stack.extend((o.__self__, o.__func__))
        elif isinstance(o, types.FunctionType):
            stack.extend(c.cell_contents for c in (o.__closure__ or ()) if _cell_filled(c))
            stack.extend((o.__defaults__ or ()))
        else:
            stack.extend(getattr(o, "__dict__", {}).values())
            stack.extend(getattr(o, n, None) for k in type(o).__mro__ for n in getattr(k, "__slots__", ()) if isinstance(n, str))
    return found


def _cell_filled(c) -> bool:
    try:
        c.cell_contents
        return True
    except ValueError:
        return False


def _fork(det, bars: pl.DataFrame, i: int):
    """Deep copy of `det` in which all held series data is replaced by its after-bar-i-perturbed twin."""
    ts_i, n = bars["ts_close"][i], bars.height
    memo: dict[int, object] = {}
    for o in _data_containers(det):
        twin = _perturbed_twin(o, i, ts_i, n)
        if twin is not None:
            memo[id(o)] = twin
    try:
        return copy.deepcopy(det, memo)
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"T1: detector state is not deep-copyable ({type(e).__name__}: {e}); fork check needs it") from e


def check_fork(factory: DetectorFactory, bars: pl.DataFrame, full, points: Iterable[int], *, future_bars: int = 2) -> None:
    """Dense look-ahead check (see the T1 header): `full` = steps of an independent plain run of the same bars."""
    n, rows, pts = bars.height, list(bars.iter_rows(named=True)), set(points)
    det, steps, snaps = _make(factory, bars), [], []
    for i, row in enumerate(rows):
        fork = _fork(det, bars, i) if i in pts else None
        step = det.update(row)
        steps.append(step)
        snaps.append(_snap(step))
        if (d := _diff(step, full[i])) is not None:
            raise AssertionError(f"T1 violated: fork-run output at bar {i} (ts_close {row['ts_close']}) differs from the plain run: {d}"
                                 " (shared or non-deterministic state)")
        if fork is None:
            continue
        if (d := _diff(step, fork.update(row))) is not None:
            raise AssertionError(f"T1 violated: output at bar {i} (ts_close {row['ts_close']}) changes when ONLY data after bar {i} "
                                 f"is perturbed (look-ahead) [{d}]")
        fut = _perturb_frame(bars, i, row["ts_close"], n).slice(i + 1, future_bars).iter_rows(named=True)
        try:
            for r in fut:
                fork.update(r)
        except Exception:  # noqa: BLE001  (a wild bar may legitimately be refused; only aliasing matters below)
            pass
        if _snap(step) != snaps[i]:
            raise AssertionError(f"T1 violated: feeding a forked copy mutated output already returned at bar {i} (shared mutable state)")
    for i, (s, snap) in enumerate(zip(steps, snaps)):
        if _snap(s) != snap:
            raise AssertionError(f"T1 violated: output returned at bar {i} (ts_close {rows[i]['ts_close']}) was mutated by later bars")


def check_t1(factory: DetectorFactory, bars: pl.DataFrame, n_trials: int = 20, seed: int = 0, *, max_edge_cuts: int | None = 100,
             max_fork_points: int | None = 400, fork: bool = True) -> None:
    """T1 truncation equivalence + dense fork look-ahead check + determinism (see the header above). Raises
    AssertionError('T1 violated ...') naming the first bar whose output differs."""
    full = _run(factory, bars)
    n = bars.height
    for i, (a, b) in enumerate(zip(full, _run(factory, bars))):
        if (d := _diff(a, b)) is not None:
            raise AssertionError(f"T1 violated: two fresh full runs differ at bar {i} (ts_close {bars['ts_close'][i]}): {d} (shared state?)")
    rng = random.Random(seed)
    edges = _edge_cuts(bars, full, max_edge_cuts)
    cuts = sorted({*(rng.randint(1, n) for _ in range(n_trials)), *edges, 1} - {n})
    for t in cuts:
        part = _run(factory, bars.head(t))
        for i in range(t):
            if (d := _diff(full[i], part[i])) is not None:
                raise AssertionError(
                    f"T1 violated: output at bar {i} (ts_close {bars['ts_close'][i]}) differs between the full run "
                    f"and the run truncated at {t} bars [{d}]")
    if fork:
        pts = set(range(n))
        if max_fork_points is not None and n > max_fork_points:
            near = sorted({max(c - 1, 0) for c in edges} | {min(c, n - 1) for c in edges})
            pts = set(near[: max_fork_points // 2]) | set(rng.sample(range(n), max_fork_points - min(len(near), max_fork_points // 2)))
        check_fork(factory, bars, full, pts)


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
            snapshots[e.event_id] = _deep_snap(e)
            _assert_deep_frozen(e.attrs, f"{e.event_id}.attrs")
            _assert_deep_frozen(e.state, f"{e.event_id}.state")
        for u in step.state_updates:
            assert u.event_id in emitted, f"T5: state update for unknown event {u.event_id}"
            assert u.known_at == now and u.known_at >= emitted[u.event_id].known_at, "T5: state update not stamped at current bar"
            _assert_deep_frozen(u.changes, f"update {u.event_id}.changes")
        for eid, e in emitted.items():
            assert _deep_snap(e) == snapshots[eid], f"T5: event {eid} changed after emission"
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


def _deep_snap(e: Event) -> str:
    """Deep JSON snapshot of an event (nested attrs/state included), so in-place nested mutation is visible."""
    return json.dumps({f.name: getattr(e, f.name) for f in dataclasses.fields(e)}, sort_keys=True, default=str)


def _assert_deep_frozen(x, path: str) -> None:
    """No plain (mutable) list/dict/set anywhere inside an emitted record."""
    if isinstance(x, FrozenDict):
        for k, v in x.items():
            _assert_deep_frozen(v, f"{path}[{k!r}]")
    elif isinstance(x, tuple):
        for i, v in enumerate(x):
            _assert_deep_frozen(v, f"{path}[{i}]")
    elif isinstance(x, (dict, list, set, bytearray, np.ndarray)):
        raise AssertionError(f"T5: {path} holds a mutable {type(x).__name__}")


def _setitem(m) -> None:
    m["_x"] = 1


def fold_state(event: Event, updates: Iterable[StateUpdate], as_of: dt.datetime) -> dict:
    """State of `event` as known at `as_of`: initial state + updates with known_at <= as_of, in order."""
    s = dict(event.state)
    for u in sorted((u for u in updates if u.event_id == event.event_id and u.known_at <= as_of), key=lambda u: u.known_at):
        s.update(u.changes)
    return s


def assert_detector_contract(factory: DetectorFactory, bars: pl.DataFrame | None = None, *, n_trials: int = 20,
                             require_events: bool = True, **t1_kw) -> None:
    """The one-liner: T1 + T4 + T5 on `bars` (default: 400 deterministic random-walk bars)."""
    bars = random_bars() if bars is None else bars
    check_t1(factory, bars, n_trials, **t1_kw)
    check_t4(factory, bars, require_events)
    check_t5(factory, bars, require_events)
