"""D2/D3 market structure state + BOS/CHoCH break events (docs/smc-spec.md §4), incremental and causal.

Composition: `MarketStructure` drives one `SwingPivots` and one `Displacement` from the same bar stream in a
single pass and never re-implements pivots. Both scales ("int" n=3, "ext" n=15 on M5; d-442d) run independently
off that swing stream; the structure state of one scale never reads the other.

Order inside bar t (documented choice)
  1. swings confirmed at t are registered FIRST, 2. the break test on close[t] runs SECOND.
  A swing confirmed at t is known at t's close, so it may define the protected level used for t's break test
  (e.g. a new swing high confirmed at t makes its originating low the protected low at t). A swing confirmed at t
  can never itself be broken at t (strict/non-strict pivot rule: close[t] cannot pass it).

Rules (per scale; mid prices, d-e3d1; CLOSE breaks only, d-0702)
- state in {+1 bull, -1 bear, 0 range}. Starts 0. The first close beyond the last unbroken confirmed swing
  (either side) is emitted as a `bos` with state_before 0 and sets the state to that direction (no prevailing
  trend exists, so it cannot be a CHoCH).
- BOS: state s != 0 and close beyond the LAST (most recently confirmed) unbroken swing in direction s.
- CHoCH: state s != 0 and close beyond the protected swing: bull -> the swing low that produced the latest
  confirmed swing high (SwingPivots `prev_opposite_*` of that high); bear -> mirror. The state flips at once.
  Normal protected swing: None (no CHoCH possible) if it was already broken. If both a CHoCH and a BOS hold on
  one bar, CHoCH wins. One break event per scale per bar.
  Prior-trend extreme (d-442d refinement): right after a CHoCH, the protected level is the extreme swing of the
  prior trend = the latest confirmed swing of the OLD state's side on this scale at the CHoCH bar (after a
  bearish CHoCH the latest confirmed swing high; mirrored for bullish). Justification: it is the only causal,
  confirmed swing that marks the top/bottom the CHoCH just rejected, and in a bull leg the latest confirmed
  high is the one the leg's last impulse was built from; a not-yet-confirmed higher extreme cannot be known.
  It is protected even if a BOS already broke it (price re-closing beyond it is a failed CHoCH). A close beyond
  it fires a CHoCH back and a new prior-trend extreme is set the same way. It stays protected until a fresh
  swing of the NEW state's side is confirmed (after a bearish CHoCH, a new swing low confirmed after the
  CHoCH bar, registered on the bar it confirms), then the normal rule applies again.
  Late-confirmed extreme (confirmation lag n): while `extreme` is set, a swing of the OLD state's side that is
  registered with its PIVOT bar at or before the CHoCH bar and is MORE extreme than the current `extreme`
  (higher high after a bearish CHoCH, lower low after a bullish one) replaces it, from its confirmation bar on.
  This is the true top/bottom the CHoCH rejected, merely confirmed n bars late; only confirmed swings are used,
  so it stays causal. Old-side swings whose pivot is AFTER the CHoCH bar are new-trend structure and are ignored
  here. Order on a bar: swings register first, so a fresh new-side swing confirmed on the very bar of a
  failed-CHoCH close clears `extreme` before the break test (the normal protected rule then judges that close).
- Each swing level is broken once: on every bar, every unbroken swing the close is beyond is marked broken
  (silently if it is not the event level), so distances to unbroken levels are always positive.
- Wicks never change state. A wick beyond a level that closes back inside is a sweep (another package);
  here it only sets the `wick_through_*` features. Event attr `wick_only` is always False (events are
  close-confirmed); it exists so wick-variant consumers can union columns.

Events: type "bos"/"choch", direction +-1 (break direction), price = broken level, id
`structure:{tf}:{scale}:{type}:{ts_close}`; known_at = break bar close.
anchor_at = the broken swing's CONFIRMATION known_at (not its pivot bar): the level only existed for a causal
observer from then on, and it keeps anchor_at <= known_at and off the look-ahead-prone pivot bar. The pivot
bar is in attrs `level_pivot_at`.
attrs: scale, level_id, level_pivot_at, level_known_at, level_pivot_idx, level_origin_id/_price (the opposite
  swing that produced the level), protected_id (protected swing before the break, may be None), break_idx,
  broken_at (== known_at; swing events belong to SwingPivots, so no StateUpdate is emitted on them),
  close, break_margin_atr (|close-level|/ATR[t-1], None in ATR warmup), disp_score, disp (bool), disp_dir,
  disp_aligned (disp and disp_dir == direction), state_before, state_after, first_break, levels_consumed,
  wick_only (False).
Features per scale s in {int, ext}, prefix `struct_{s}_`: state, seq_state (convention A: last two confirmed
  highs and lows both ascending +1 / descending -1 / else carried), bos, choch (signed event direction on this
  bar, else 0), bars_since_bos, bars_since_choch (rows, NaN if none), dist_protected_atr (signed, positive =
  close on the safe side, NaN if state 0/no protected), dist_high_atr / dist_low_atr (last unbroken swing
  high above / low below the close, in ATR[t-1]; NaN if none), wick_through_up / _dn (high above the last
  unbroken high / low below the last unbroken low without a close beyond), wick_through_protected.
Plus the displacement features pass through unchanged (disp, disp_score, ...).
"""

from __future__ import annotations

import datetime as dt
import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from tcn_alpha.smc.core import Bar, Detector, Event, Step
from tcn_alpha.smc.displacement import Displacement
from tcn_alpha.smc.indicators import ATR
from tcn_alpha.smc.swings import SwingPivots

_NAN = math.nan


@dataclass(eq=False)
class _Level:
    event_id: str
    kind: int  # +1 swing high, -1 swing low
    price: float
    pivot_at: dt.datetime
    known_at: dt.datetime
    pivot_idx: int
    origin: _Level | None  # the opposite swing that produced this one (SwingPivots prev_opposite)
    broken: bool = False


@dataclass
class _Scale:
    name: str
    state: int = 0
    seq_state: int = 0
    by_id: dict[str, _Level] = field(default_factory=dict)
    latest: dict[int, _Level] = field(default_factory=dict)  # latest confirmed level per kind
    unbroken: dict[int, list[_Level]] = field(default_factory=lambda: {1: [], -1: []})  # confirmation order
    last_two: dict[int, deque] = field(default_factory=lambda: {1: deque(maxlen=2), -1: deque(maxlen=2)})
    bos_idx: int | None = None
    choch_idx: int | None = None
    extreme: _Level | None = None  # prior-trend extreme protecting the new state until a fresh swing confirms

    def protected(self) -> _Level | None:
        """Bull: the low that produced the latest swing high. Bear: the high that produced the latest low."""
        if self.state == 0:
            return None
        if self.extreme is not None:
            return self.extreme
        top = self.latest.get(self.state)
        p = top.origin if top else None
        return p if p is not None and not p.broken else None

    def last_unbroken(self, kind: int) -> _Level | None:
        lv = self.unbroken[kind]
        return lv[-1] if lv else None


def _beyond(kind: int, level: _Level, close: float) -> bool:
    return close > level.price if kind > 0 else close < level.price


class MarketStructure(Detector):
    name = "structure"

    def __init__(self, tf: str, *, n_int: int = 3, n_ext: int = 15, atr_n: int = 14,
                 disp_params: Mapping[str, Any] | None = None) -> None:
        super().__init__(tf)
        self._swings = SwingPivots(tf, n_int=n_int, n_ext=n_ext, atr_n=atr_n)
        self._disp = Displacement(tf, atr_n=atr_n, **dict(disp_params or {}))
        self._atr = ATR(atr_n)  # ATR[t-1] for margins/distances (read before this bar is fed)
        self.scales = {"int": _Scale("int"), "ext": _Scale("ext")}
        self._idx = -1

    # ------------------------------------------------------------------ swing registration
    def _register(self, ev: Event) -> None:
        sc = self.scales[ev.attrs["scale"]]
        oid = ev.attrs["prev_opposite_id"]
        lv = _Level(ev.event_id, ev.direction, ev.price, ev.anchor_at, ev.known_at, ev.attrs["anchor_idx"],
                    sc.by_id.get(oid) if oid else None)
        sc.by_id[lv.event_id] = lv
        sc.latest[lv.kind] = lv
        sc.unbroken[lv.kind].append(lv)
        sc.last_two[lv.kind].append(lv.price)
        if sc.extreme is not None:
            if lv.kind == sc.state:
                sc.extreme = None  # fresh swing on the new state's side: normal protected rule resumes
            elif (sc.choch_idx is not None and lv.pivot_idx <= sc.choch_idx
                  and (lv.price - sc.extreme.price) * lv.kind > 0):
                sc.extreme = lv  # the true top/bottom confirmed late (lag n): pivot at/before the CHoCH, more extreme
        h, l = sc.last_two[1], sc.last_two[-1]
        if len(h) == 2 and len(l) == 2:
            if h[1] > h[0] and l[1] > l[0]:
                sc.seq_state = 1
            elif h[1] < h[0] and l[1] < l[0]:
                sc.seq_state = -1  # otherwise carry (convention A)

    # ------------------------------------------------------------------ break test
    def _scale_step(self, sc: _Scale, bar: Bar, atr: float | None, disp: Mapping[str, Any]) -> tuple[list[Event], dict]:
        ts, close, hi, lo = bar["ts_close"], bar["mid_c"], bar["mid_h"], bar["mid_l"]
        usable = atr is not None and atr > 0
        ref = {1: sc.last_unbroken(1), -1: sc.last_unbroken(-1)}
        prot = sc.protected()
        was_extreme = prot is not None and prot is sc.extreme
        before = sc.state

        pick: tuple[str, int, _Level] | None = None
        if before != 0:
            if prot is not None and _beyond(prot.kind, prot, close):
                pick = ("choch", -before, prot)
            elif ref[before] is not None and _beyond(before, ref[before], close):
                pick = ("bos", before, ref[before])
        else:
            cands = [(abs(close - ref[k].price), k) for k in (1, -1) if ref[k] is not None and _beyond(k, ref[k], close)]
            if cands:
                k = max(cands)[1]
                pick = ("bos", k, ref[k])

        feats_wick = {
            "wick_through_up": int(ref[1] is not None and hi > ref[1].price and close <= ref[1].price),
            "wick_through_dn": int(ref[-1] is not None and lo < ref[-1].price and close >= ref[-1].price),
            "wick_through_protected": int(prot is not None and (
                (prot.kind < 0 and lo < prot.price and close >= prot.price) or
                (prot.kind > 0 and hi > prot.price and close <= prot.price))),
        }

        consumed = 0
        for k in (1, -1):  # every unbroken swing the close is beyond is now broken (once)
            keep = []
            for lv in sc.unbroken[k]:
                if _beyond(k, lv, close):
                    lv.broken = True
                    consumed += 1
                else:
                    keep.append(lv)
            sc.unbroken[k] = keep

        events: list[Event] = []
        if pick is not None:
            typ, direction, lvl = pick
            sc.state = direction
            if typ == "bos":
                sc.bos_idx = self._idx
            else:
                sc.choch_idx = self._idx
                sc.extreme = sc.latest.get(before)  # prior-trend extreme (latest confirmed swing of the old side)
            dflag = bool(disp["disp"])
            events.append(Event(
                event_id=f"{self.name}:{self.tf}:{sc.name}:{typ}:{ts.isoformat()}", type=typ, direction=direction,
                tf=self.tf, known_at=ts, anchor_at=lvl.known_at, price=lvl.price,
                attrs={"scale": sc.name, "level_id": lvl.event_id, "level_pivot_at": lvl.pivot_at.isoformat(),
                       "level_known_at": lvl.known_at.isoformat(), "level_pivot_idx": lvl.pivot_idx,
                       "level_origin_id": lvl.origin.event_id if lvl.origin else None,
                       "level_origin_price": lvl.origin.price if lvl.origin else None,
                       "protected_id": prot.event_id if prot else None, "protected_is_extreme": was_extreme, "break_idx": self._idx,
                       "broken_at": ts.isoformat(), "close": close,
                       "break_margin_atr": abs(close - lvl.price) / atr if usable else None,
                       "disp_score": None if math.isnan(disp["disp_score"]) else disp["disp_score"],
                       "disp": dflag, "disp_dir": disp["disp_dir"], "disp_aligned": dflag and disp["disp_dir"] == direction,
                       "state_before": before, "state_after": direction, "first_break": before == 0,
                       "levels_consumed": consumed, "wick_only": False}))

        # features, after this bar's processing
        p2 = sc.protected()
        if p2 is not None and usable:
            dist_p = ((close - p2.price) if p2.kind < 0 else (p2.price - close)) / atr
        else:
            dist_p = _NAN
        h2, l2 = sc.last_unbroken(1), sc.last_unbroken(-1)
        s = f"struct_{sc.name}_"
        f = {
            s + "state": sc.state, s + "seq_state": sc.seq_state,
            s + "bos": events[0].direction if events and events[0].type == "bos" else 0,
            s + "choch": events[0].direction if events and events[0].type == "choch" else 0,
            s + "bars_since_bos": self._idx - sc.bos_idx if sc.bos_idx is not None else _NAN,
            s + "bars_since_choch": self._idx - sc.choch_idx if sc.choch_idx is not None else _NAN,
            s + "dist_protected_atr": dist_p,
            s + "dist_high_atr": (h2.price - close) / atr if h2 and usable else _NAN,
            s + "dist_low_atr": (close - l2.price) / atr if l2 and usable else _NAN,
            **{s + k: v for k, v in feats_wick.items()},
        }
        return events, f

    def _step(self, bar: Bar) -> Step:
        self._idx += 1
        atr_prev = self._atr.value  # ATR[t-1]: read BEFORE this bar is fed
        sw = self._swings.update(bar)
        dp = self._disp.update(bar)
        for ev in sw.events:  # swings confirmed at t are registered before t's break test (see module doc)
            self._register(ev)
        events: list[Event] = []
        feats: dict[str, Any] = dict(dp.features)
        for sc in self.scales.values():
            e, f = self._scale_step(sc, bar, atr_prev, dp.features)
            events += e
            feats.update(f)
        self._atr.update(bar["mid_h"], bar["mid_l"], bar["mid_c"])  # after all reads
        return Step(events=tuple(events), features=feats)
