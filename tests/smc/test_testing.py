"""The harness itself: leaky dummy detectors must be CAUGHT deterministically (independent of the random cut draw),
and clean detectors must pass. Dummies follow the adversarial review (peek rates, session-close-only peek, StateUpdate
carrying t+1 data, factory closing over the full frame, shared aliasing, nested mutation)."""

import numpy as np
import polars as pl
import pytest

from tcn_alpha.smc.core import Detector, Event, FrozenDict, FrozenList, StateUpdate, Step, run_detector
from tcn_alpha.smc.testing import check_t1, check_t5, random_bars

B = random_bars(400, seed=0)
FULL = B


def mk_event(bar, eid, attrs=None, state=None):
    t = bar["ts_close"]
    return Event(event_id=eid, type="x", direction=1, tf="M5", known_at=t, anchor_at=t, price=bar["mid_c"], attrs=attrs or {}, state=state or {})


def special(i: int, rate: float) -> bool:
    return i > 0 and ((i + 7) * 2654435761) % 1000 < rate * 1000


class Base(Detector):
    name = "leak"

    def __init__(self, frame=None, rate=1.0, tf="M5"):
        super().__init__(tf)
        self.f, self.i, self.rate = frame, -1, rate

    def peek(self):
        j = self.i + 1
        return self.f["mid_c"][j] if self.f is not None and j < self.f.height else float("nan")


class NextBar(Base):  # feature reads the next close, every bar
    def _step(self, bar):
        self.i += 1
        return Step(features={"nxt": self.peek() - bar["mid_c"]})


class NextBarRare(Base):  # same, only on `rate` of the bars
    def _step(self, bar):
        self.i += 1
        sp = special(self.i, self.rate)
        return Step(features={"nxt": self.peek() - bar["mid_c"] if sp else 0.0})


class StateUpdPeek(Base):  # StateUpdate stamped t carries t+1 data (rarely)
    def _step(self, bar):
        self.i += 1
        ups = (StateUpdate(f"e{self.i - 1}", bar["ts_close"], {"fut": self.peek()}),) if special(self.i, self.rate) else ()
        return Step(events=(mk_event(bar, f"e{self.i}"),), state_updates=ups, features={"x": 0.0})


class SessionCloseLeak(Base):  # peeks only at the bar closing 21:00 UTC
    def _step(self, bar):
        self.i += 1
        t = bar["ts_close"]
        return Step(features={"x": self.peek() if (t.hour, t.minute) == (21, 0) else 0.0})


class ListPeek(Detector):  # python list of the full series (no polars)
    name = "listpeek"

    def __init__(self, frame):
        super().__init__("M5")
        self.c, self.i = frame["mid_c"].to_list(), -1

    def _step(self, bar):
        self.i += 1
        return Step(features={"x": self.c[self.i + 1] if special(self.i, 0.01) and self.i + 1 < len(self.c) else 0.0})


class ArrayPeek(Detector):  # numpy copy of the full series
    name = "arrpeek"

    def __init__(self, frame):
        super().__init__("M5")
        self.c, self.i = frame["mid_c"].to_numpy(), -1

    def _step(self, bar):
        self.i += 1
        return Step(features={"x": float(self.c[self.i + 1]) if special(self.i, 0.01) and self.i + 1 < len(self.c) else 0.0})


class WholeSeriesNorm(Detector):  # normalises by a whole-series statistic computed at construction
    name = "znorm"

    def __init__(self, frame):
        super().__init__("M5")
        self.mu = float(frame["mid_c"].mean())

    def _step(self, bar):
        return Step(features={"z": bar["mid_c"] - self.mu})


class ClassShared(Detector):  # class-level state shared across instances
    name = "cls"
    seen: list = []

    def __init__(self):
        super().__init__("M5")

    def _step(self, bar):
        ClassShared.seen.append(bar["mid_c"])
        return Step(features={"m": sum(ClassShared.seen[-5:]) / 5})


class AliasFeatures(Detector):  # returns one shared feature dict every bar
    name = "alias"

    def __init__(self):
        super().__init__("M5")
        self.f = {}

    def _step(self, bar):
        self.f["x"] = bar["mid_c"]
        return Step(features=self.f)


class MutNext(Detector):  # revises an emitted event's nested attrs list in place at the next bar
    name = "mutnext"

    def __init__(self):
        super().__init__("M5")
        self.i, self.prev = -1, None

    def _step(self, bar):
        self.i += 1
        evs = ()
        if self.prev is not None:
            self.prev.append(bar["mid_c"])
            self.prev = None
        if self.i % 50 == 25:
            self.prev = [0.0]
            evs = (mk_event(bar, f"e{self.i}", attrs={"conf": self.prev, "d": {"k": [1]}}, state={"lvl": [1, 2]}),)
        return Step(events=evs, features={"x": 0.0})


LEAKS = {
    "dense next-bar peek": lambda bars: NextBar(bars),
    "1% next-bar peek": lambda bars: NextBarRare(bars, rate=0.01),
    "0.5% next-bar peek": lambda bars: NextBarRare(bars, rate=0.005),
    "peek only at 21:00 close": lambda bars: SessionCloseLeak(bars),
    "StateUpdate carrying t+1": lambda bars: StateUpdPeek(bars, rate=0.01),
    "factory closes over full frame": lambda: NextBarRare(FULL, rate=0.01),
    "python list of the full series": lambda bars: ListPeek(bars),
    "numpy copy of the full series": lambda bars: ArrayPeek(bars),
    "whole-series normalisation": lambda bars: WholeSeriesNorm(bars),
    "class-level shared state": lambda: ClassShared(),
}


@pytest.mark.parametrize("label", list(LEAKS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_t1_catches_leak_regardless_of_random_cut_draw(label, seed):
    ClassShared.seen.clear()
    with pytest.raises(AssertionError, match="T1 violated"):
        check_t1(LEAKS[label], B, n_trials=0, seed=seed)  # n_trials=0: no random cuts at all


def test_fork_alone_catches_frame_peeks_that_truncation_cannot():
    for label in ("1% next-bar peek", "factory closes over full frame", "StateUpdate carrying t+1", "peek only at 21:00 close"):
        with pytest.raises(AssertionError, match="perturbed"):
            check_t1(LEAKS[label], B, n_trials=0, max_edge_cuts=0)


def test_t1_passes_clean_detectors():
    from tcn_alpha.smc.suite import DETECTORS
    for n in ("swings", "fvg"):
        check_t1(lambda n=n: DETECTORS[n]("M5"), B)


def test_fork_samples_long_series():
    check_t1(lambda: NextBarRare(None), random_bars(1200, seed=2), max_fork_points=100)


# ----------------------------------------------------------------------------- deep immutability (T5)

def test_nested_mutation_cannot_reach_emitted_events_and_t5_passes():
    r = run_detector(MutNext(), B)
    e = next(e for st in r.steps for e in st.events)
    assert e.attrs["conf"] == [0.0] and e.attrs["conf"] == (0.0,)  # the detector's later append() never touched the event
    assert isinstance(e.attrs, FrozenDict) and isinstance(e.attrs["conf"], FrozenList) and isinstance(e.attrs["d"], FrozenDict)
    assert r.events["attrs"][0] == '{"conf": [0.0], "d": {"k": [1]}}' and r.events["state"][0] == '{"lvl": [1, 2]}'
    check_t5(lambda: MutNext(), B, require_events=True)


@pytest.mark.parametrize("bad", [{"s": {1, 2}}, {"a": np.zeros(2)}, {"o": object()}, {"n": [1, {2}]}])
def test_event_rejects_mutable_or_unknown_attr_types(bad):
    with pytest.raises(TypeError, match="mutable/unsupported"):
        mk_event({"ts_close": B["ts_close"][0], "mid_c": 1.0}, "z", attrs=bad)


def test_nested_containers_are_read_only_and_json_is_unchanged():
    e = mk_event({"ts_close": B["ts_close"][0], "mid_c": 1.0}, "z", attrs={"l": [1, [2, 3]], "d": {"k": [4]}}, state={"t": (5, 6)})
    for fn in (lambda: e.attrs["d"].__setitem__("k", 1), lambda: e.attrs["d"]["k"].append(1), lambda: e.attrs["l"][1].append(1),
               lambda: e.attrs["d"].update(a=1), lambda: e.attrs["l"].__setitem__(0, 1)):
        with pytest.raises((TypeError, AttributeError)):
            fn()
    assert e.attrs == {"l": [1, [2, 3]], "d": {"k": [4]}} and e.state["t"] == (5, 6)
    import copy
    import pickle
    assert copy.deepcopy(e) == e and pickle.loads(pickle.dumps(e)).attrs == e.attrs
    from tcn_alpha.smc.core import events_frame
    assert events_frame([e])["attrs"][0] == '{"d": {"k": [4]}, "l": [1, [2, 3]]}'


def test_t5_catches_event_that_smuggles_a_mutable_nested_container():
    class Smuggle(MutNext):
        def _step(self, bar):
            s = super()._step(bar)
            for e in s.events:
                object.__setattr__(e, "attrs", {"conf": [1.0]})  # bypasses construction-time freezing
            return s

    with pytest.raises(AssertionError, match="holds a mutable"):
        check_t5(lambda: Smuggle(), B)

    class Rewrite(MutNext):
        def __init__(self):
            super().__init__()
            self.kept = None

        def _step(self, bar):
            if self.kept is not None:
                object.__setattr__(self.kept, "attrs", FrozenDict({"conf": (9.0,)}))
            s = super()._step(bar)
            self.kept = s.events[0] if s.events else self.kept
            return s

    with pytest.raises(AssertionError, match="changed after emission"):
        check_t5(lambda: Rewrite(), B)


# ----------------------------------------------------------------------------- Detector.update contracts

def test_update_copies_features_and_enforces_stable_keys():
    rows = list(B.head(5).iter_rows(named=True))
    d = AliasFeatures()
    out = [d.update(r).features for r in rows]
    assert [o["x"] for o in out] == [r["mid_c"] for r in rows]  # not all equal to the last bar

    class Drift(Detector):
        name = "drift"

        def _step(self, bar):
            return Step(features={"a": 1.0} if bar["ts_close"] < rows[2]["ts_close"] else {"a": 1.0, "b": 2.0})

    d2 = Drift("M5")
    d2.update(rows[0]); d2.update(rows[1])
    with pytest.raises(ValueError, match=r"feature keys changed.*new=\['b'\]"):
        d2.update(rows[2])
