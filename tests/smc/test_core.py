import dataclasses
import datetime as dt

import polars as pl
import pytest

from tcn_alpha.smc.core import Detector, Event, StateUpdate, Step, join_known_at, run_detector
from tcn_alpha.smc.indicators import ATR
from tcn_alpha.smc.testing import (T0, assert_detector_contract, check_t1, check_t4, check_t5, fold_state, make_bars,
                                random_bars)

UTC = dt.timezone.utc
T1_ = T0 + dt.timedelta(minutes=5)


def ev(**kw):
    base = dict(event_id="e1", type="x", direction=1, tf="M5", known_at=T1_, anchor_at=T0, price=1.1)
    return Event(**{**base, **kw})


def test_event_rejects_known_before_anchor():
    with pytest.raises(ValueError, match="known_at"):
        ev(known_at=T0, anchor_at=T1_)


@pytest.mark.parametrize("kw", [dict(price=None), dict(direction=2), dict(top=1.0, bottom=2.0, price=None),
                                dict(known_at=dt.datetime(2024, 1, 1))])
def test_event_validation(kw):
    with pytest.raises(ValueError):
        ev(**kw)


def test_event_zone_and_immutability():
    e = ev(price=None, top=1.2, bottom=1.1, attrs={"a": 1})
    with pytest.raises(dataclasses.FrozenInstanceError):
        e.direction = -1
    with pytest.raises(TypeError):
        e.attrs["a"] = 2


def test_event_copies_input_dict():
    src = {"a": 1}
    e = ev(attrs=src)
    src["a"] = 99
    assert e.attrs["a"] == 1


def test_atr_wilder_hand_checked():
    a = ATR(3)
    for h, l, c in [(2, 1, 1.5), (2.5, 1.5, 2), (3, 1.8, 2.5)]:
        assert a.value is None
        a.update(h, l, c)
    # TRs: 1, max(1,1,0)=1, max(1.2,1,0.2)=1.2 -> mean 1.0666...
    assert a.value == pytest.approx((1 + 1 + 1.2) / 3)
    a.update(3.5, 2.5, 3)  # TR = max(1, 1, 0) = 1
    assert a.value == pytest.approx(3.2 / 3 + (1 - 3.2 / 3) / 3)


class Echo(Detector):
    """Emits a point event on every bar closing above its open; state update on the next bar."""
    name = "echo"

    def __init__(self, tf="M5"):
        super().__init__(tf)
        self.prev = None

    def _step(self, bar):
        ts = bar["ts_close"]
        ups = ()
        if self.prev:
            ups = (StateUpdate(self.prev, ts, {"seen": ts.isoformat()}),)
            self.prev = None
        events = ()
        if bar["mid_c"] > bar["mid_o"]:
            events = (Event(f"echo:{ts.isoformat()}", "echo", 1, self.tf, ts, ts, price=bar["mid_c"], state={"seen": None}),)
            self.prev = events[0].event_id
        return Step(events, ups, {"up": int(bool(events))})


class Leaky(Echo):
    """Deliberately broken: fires when the NEXT bar closes higher, reading a full-series copy."""
    name = "leaky"

    def __init__(self, all_bars, tf="M5"):
        super().__init__(tf)
        self.closes = all_bars["mid_c"].to_list()
        self.i = -1

    def _step(self, bar):
        self.i += 1
        ts = bar["ts_close"]
        nxt = self.closes[self.i + 1] if self.i + 1 < len(self.closes) else None
        events = ()
        if nxt is not None and nxt > bar["mid_c"]:
            events = (Event(f"leaky:{ts.isoformat()}", "leaky", 1, self.tf, ts, ts, price=bar["mid_c"]),)
        return Step(events, (), {"up_next": int(bool(events))})


def test_harness_passes_clean_detector():
    assert_detector_contract(Echo)


def test_t1_catches_leaky_detector():
    bars = random_bars(120, seed=3)
    with pytest.raises(AssertionError, match="T1 violated"):
        check_t1(Leaky, bars)


def test_t5_catches_mutated_event_and_misstamped_update():
    bars = random_bars(60, seed=5)

    class BadStamp(Echo):
        def _step(self, bar):
            s = super()._step(bar)
            return Step(s.events, tuple(StateUpdate(u.event_id, u.known_at - dt.timedelta(minutes=1), u.changes)
                                        for u in s.state_updates), s.features)

    with pytest.raises(ValueError, match="state update"):
        check_t5(BadStamp, bars)

    class Retro(Echo):  # emits an event stamped on an earlier bar
        def _step(self, bar):
            s = super()._step(bar)
            return Step(tuple(dataclasses.replace(e, known_at=e.known_at - dt.timedelta(minutes=5), anchor_at=T0 - dt.timedelta(days=1))
                              for e in s.events), (), s.features)

    with pytest.raises(ValueError, match="known_at"):
        check_t5(Retro, bars)

    class Dup(Echo):
        def _step(self, bar):
            s = super()._step(bar)
            return Step(tuple(dataclasses.replace(e, event_id="same") for e in s.events), (), s.features)

    with pytest.raises(AssertionError, match="twice"):
        check_t5(Dup, bars)


def test_t4_requires_events():
    flat = make_bars([(1.1, 1.1, 1.1, 1.1)] * 5)
    with pytest.raises(AssertionError, match="no events"):
        check_t4(Echo, flat)


def test_detector_enforces_order_and_stamping():
    bars = random_bars(5)
    d = Echo()
    rows = list(bars.iter_rows(named=True))
    d.update(rows[1])
    with pytest.raises(ValueError, match="increasing"):
        d.update(rows[0])


def test_chunked_equals_single_and_fold_state():
    bars = random_bars(80, seed=7)
    a = run_detector(Echo(), bars)
    d = Echo()
    steps = d.update_many(bars.head(30)) + d.update_many(bars.tail(50))
    assert steps == a.steps
    e = next(e for s in a.steps for e in s.events)
    ups = [u for s in a.steps for u in s.state_updates]
    assert fold_state(e, ups, e.known_at)["seen"] is None
    assert fold_state(e, ups, e.known_at + dt.timedelta(minutes=5))["seen"] is not None
    assert e.state["seen"] is None  # event itself untouched


def test_run_detector_tables():
    bars = random_bars(50, seed=1)
    r = run_detector(Echo(), bars)
    assert r.features.height == 50 and r.features["ts_close"].dtype == bars["ts_close"].dtype
    assert r.events["known_at"].dtype == bars["ts_close"].dtype
    assert r.events.height == int(r.features["up"].sum())


class NullThenNaN(Detector):
    """Feature is None for 150 bars (> polars' default 100-row schema inference), then NaN, then a float."""

    name = "nullnan"

    def __init__(self) -> None:
        super().__init__("M5")
        self.i = -1

    def _step(self, bar):
        self.i += 1
        return Step(features={"x": None if self.i < 150 else (float("nan") if self.i < 160 else 1.5), "y": 1})


def test_run_detector_features_survive_long_null_prefix_then_nan():
    r = run_detector(NullThenNaN(), random_bars(200, seed=1))
    x = r.features["x"]
    assert x.dtype == pl.Float64 and x.null_count() == 150 and x.is_nan().sum() == 10 and x[-1] == 1.5


def test_join_uses_known_at_only():
    bars = make_bars([(1, 2, 0, 1)] * 4)
    pivot = pl.DataFrame({"event_id": ["p"], "known_at": [bars["ts_close"][2]], "anchor_at": [bars["ts_close"][0]],
                          "price": [1.0]}).with_columns(pl.col("known_at", "anchor_at").cast(bars["ts_close"].dtype))
    j = join_known_at(bars.select("ts_close"), pivot)
    assert j["event_id"].to_list() == [None, None, "p", "p"]  # not visible at bar 0 (anchor) or bar 1
    assert "anchor_at" not in j.columns
    assert join_known_at(bars.select("ts_close"), pivot, how="exact")["event_id"].to_list() == [None, None, "p", None]
    with pytest.raises(ValueError):
        join_known_at(bars.rename({"ts_close": "anchor_at"}), pivot, time_col="anchor_at")


def test_join_ties_are_deterministic_and_caller_row_order_is_kept():
    bars = make_bars([(1, 2, 0, 1)] * 6)
    ts = bars["ts_close"]
    evs = [Event(event_id=f"t{k}", type="x", direction=1, tf="M5", known_at=ts[2], anchor_at=ts[2], price=float(k)) for k in range(5)]
    from tcn_alpha.smc.core import events_frame
    import random
    picks = set()
    for s in range(10):
        random.Random(s).shuffle(evs)
        picks.add(join_known_at(bars.select("ts_close"), events_frame(evs), how="asof")["event_id"][5])
        ex = join_known_at(bars.select("ts_close"), events_frame(evs), how="exact")
        assert ex["event_id"].drop_nulls().to_list() == ["t0", "t1", "t2", "t3", "t4"]
    assert picks == {"t4"}  # greatest event_id wins the tie, whatever the input order
    shuffled = bars.select("ts_close").sample(fraction=1.0, shuffle=True, seed=3)
    out = join_known_at(shuffled, events_frame(evs), how="asof")
    assert out["ts_close"].to_list() == shuffled["ts_close"].to_list()
    assert [e is not None for e in out["event_id"]] == [t >= ts[2] for t in shuffled["ts_close"]]


def test_freeze_is_deep_and_rejects_unknown_types():
    from tcn_alpha.smc.core import FrozenDict, FrozenList, freeze
    f = freeze({"a": [1, {"b": [2]}], "t": (3,), "n": None})
    assert isinstance(f["a"], FrozenList) and isinstance(f["a"][1], FrozenDict) and isinstance(f["a"][1]["b"], FrozenList)
    assert f == {"a": [1, {"b": [2]}], "t": [3], "n": None} and [3] == f["t"] and f["t"] != [4]
    for bad in ({1}, bytearray(b"x"), object()):
        with pytest.raises(TypeError, match="mutable/unsupported"):
            freeze({"k": [bad]})
    with pytest.raises(AttributeError):
        StateUpdate("e", T1_, {"c": [1]}).changes["c"].append(2)
    with pytest.raises(TypeError):
        StateUpdate("e", T1_, {"c": [1]}).changes["c"][0] = 2
