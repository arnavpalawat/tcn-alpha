"""D9 structure-break-linked order block + running mitigation state (docs/smc-spec.md §4 D9, §9 D1-D3, D8).

Composition (lockstep, nothing re-implemented): one `MarketStructure` (swings, displacement, BOS/CHoCH), one `FVG`
and optionally one `LevelRegistry` are fed every bar in order. This detector only looks BACK through a bounded ring
buffer (`lookback` bars) of already-closed bars.

Event (type "order_block", id `ob:{tf}:{scale}:{break known_at}`; one break per scale per bar, so ids are unique)
  At the bar c where a BOS/CHoCH fires on `scale`: bull OB (break direction +1) = the LAST down-close candle
  (mid_c < mid_o) in the window (swing_anchor, c-1], bear mirrors (last up-close). swing_anchor = the broken
  swing's PIVOT bar (structure attr `level_pivot_idx`): the pivot bar itself and bar c are both excluded. Doji
  (close == open) is neither. zone top/bottom = that candle's mid high/low. known_at = c; anchor_at = the OB
  candle's ts_close (<= known_at). If the window holds no opposite candle (or it lies outside the ring buffer) NO
  event is emitted; it is counted in features `ob_{s}_no_candle` (this bar) / `ob_{s}_n_no_candle` (cumulative).
  attrs: scale, break_type, break_event_id, break_idx, ob_idx, bars_back, swing_anchor_at, body_top/body_bottom
  (open/close extremes), height_atr (ATR[c-1], None in warmup), disp_score (MAX unsigned structure disp_score over
  bars (ob, c], None if all NaN), fvg_left (an FVG event of the OB direction with known_at in (ob, c]),
  liquidity_taken, liquidity_types (see below). `disp`/`fvg_left`/`liquidity_taken` stay separate attrs (§8).
  liquidity_taken (causal): the OB candle's executable extreme (bull: bid_l, bear: ask_h) went through a level that
  was already known strictly BEFORE the OB candle closed and not yet traded through: (a) a confirmed swing low
  (bull) / high (bear) of the same scale that no bar between its pivot and the OB candle traded through, or (b) a
  non-placebo registry level of side SSL (bull) / BSL (bear) with known_at < OB close and swept_at None or >= OB
  close. EqualLevels is not consulted (follow-up). Swing scan is limited to the ring buffer.
  Initial state (USER DECISION #6): the buffered bars in (ob, c] (c INCLUDED, all with ts <= known_at, so causal)
  are replayed against the zone with the same rules as the State section below (executable-side wick touch,
  mid-close mitigation, mid-close invalidation, stopping at the first invalidation). The result is written into
  {touched_at, mitigated_close_at, invalidated_at, ended_at} with those bars' timestamps (None if not reached),
  so an OB can be born touched, mitigated or even already invalidated. An OB already invalidated at birth is
  still emitted (with that state) but is NOT tracked, not counted as active, and gets no later updates.

State (StateUpdates only for bars strictly AFTER known_at; bars up to known_at are in the initial state)
  touched_at          first WICK on the executable side: bull bid_l <= top (price returns DOWN, sells hit the bid);
                      bear ask_h >= bottom (UP, ask). Mid prices never decide touches (D3).
  mitigated_close_at  first mid_c inside [bottom, top]
  invalidated_at      mid_c beyond the far edge (bull < bottom, bear > top); ended_at = invalidated_at, tracking stops.
  Expiry (documented rule): an OB not invalidated is dropped at age >= `max_age` bars ({expired_at, ended_at}); the
  oldest are dropped past `max_active` per scale ({untracked_at, ended_at}). Both keep the book bounded.
  A close beyond the far edge implies the wick touched, so touch + invalidation can share one bar. No breaker
  blocks (D8): invalidation is terminal.

Features (per scale s, prefix `ob_{s}_`; ATR = ATR[t-1]; NaN when unavailable), after this bar's processing, over
ACTIVE (not invalidated/expired) OBs including one born at this bar (unless born invalidated):
  new (+1/-1/0), no_candle, n_no_candle, n_bull, n_bear, inside (close within any active zone), n_near (active zones
  within `near_atr` ATR), and for side in {bull, bear} = the nearest active OB of that side by |distance| (newest
  wins ties): {side}_dist_atr / {side}_dist_pips (signed: close - top if above the zone, close - bottom if below,
  0 inside; positive = zone below price), {side}_age (bars), {side}_disp_score, {side}_fvg_left, {side}_liq_taken,
  {side}_touched (0/1).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from tcn_alpha.smc.core import Bar, Detector, Event, StateUpdate, Step
from tcn_alpha.smc.fvg import FVG
from tcn_alpha.smc.indicators import ATR
from tcn_alpha.smc.registry import BSL, SSL, LevelRegistry
from tcn_alpha.smc.structure import MarketStructure

_NAN = math.nan
_SIDES = ((1, "bull"), (-1, "bear"))


@dataclass(frozen=True)
class _Bar:
    idx: int
    ts: Any
    o: float
    h: float
    l: float
    c: float
    bid_l: float
    ask_h: float
    disp: float  # structure disp_score (NaN in warmup)
    fvg_dir: int  # direction of an FVG known at this bar, else 0


@dataclass
class _OB:
    event_id: str
    direction: int
    top: float
    bottom: float
    born_idx: int
    disp_score: float | None
    fvg_left: bool
    liq: bool
    touched: bool = False
    mitigated: bool = False

    def dist(self, close: float) -> float:
        return close - self.top if close > self.top else (close - self.bottom if close < self.bottom else 0.0)


class OrderBlocks(Detector):
    name = "ob"

    def __init__(self, tf: str, scale: str = "int", *, lookback: int = 500, max_age: int = 1000, max_active: int = 30,
                 near_atr: float = 1.0, pip: float = 0.0001, with_registry: bool = True, atr_n: int = 14,
                 structure_params: Mapping[str, Any] | None = None, fvg_params: Mapping[str, Any] | None = None,
                 registry_params: Mapping[str, Any] | None = None) -> None:
        super().__init__(tf)
        if scale not in ("int", "ext", "both"):
            raise ValueError("scale must be 'int', 'ext' or 'both'")
        if min(lookback, max_age, max_active) < 1:
            raise ValueError("lookback, max_age, max_active must be >= 1")
        self.scales = ("int", "ext") if scale == "both" else (scale,)
        self.max_age, self.max_active, self.near_atr, self.pip = max_age, max_active, near_atr, pip
        self._ms = MarketStructure(tf, atr_n=atr_n, **dict(structure_params or {}))
        self._fvg = FVG(tf, atr_n=atr_n, **dict(fvg_params or {}))
        self._reg = LevelRegistry(tf, pip=pip, atr_n=atr_n, **dict(registry_params or {})) if with_registry else None
        self._atr = ATR(atr_n)
        self._buf: deque[_Bar] = deque(maxlen=lookback)
        self._active: dict[str, list[_OB]] = {s: [] for s in self.scales}
        self._n_none = {s: 0 for s in self.scales}
        self._idx = -1

    # ------------------------------------------------------------------ construction at the break bar
    def _liquidity(self, scale: str, d: int, ob: _Bar) -> list[str]:
        """Level types swept by the OB candle's executable extreme (see module doc). Look-back only."""
        out: list[str] = []
        first = self._buf[0].idx
        for lv in reversed(self._ms.scales[scale].by_id.values()):
            if lv.pivot_idx < first:
                break
            if lv.kind != -d or lv.known_at >= ob.ts:
                continue
            between = [b for b in self._buf if lv.pivot_idx < b.idx < ob.idx]
            if d > 0 and ob.bid_l < lv.price and all(b.bid_l >= lv.price for b in between):
                out.append("swing_low")
            elif d < 0 and ob.ask_h > lv.price and all(b.ask_h <= lv.price for b in between):
                out.append("swing_high")
        if self._reg is not None:
            side = SSL if d > 0 else BSL
            for r in self._reg.levels():
                e = r["event"]
                if e.attrs["side"] != side or e.attrs["group"] == "placebo" or e.known_at >= ob.ts:
                    continue
                if r["swept_at"] is not None and r["swept_at"] < ob.ts:
                    continue
                if (ob.bid_l < e.price) if d > 0 else (ob.ask_h > e.price):
                    out.append(e.attrs["level_type"])
        return sorted(set(out))

    def _build(self, brk: Event, atr: float | None) -> tuple[Event | None, _OB | None]:
        sc, d, c = brk.attrs["scale"], brk.direction, self._idx
        pivot = brk.attrs["level_pivot_idx"]
        ob = next((b for b in reversed(self._buf) if pivot < b.idx < c and (b.c < b.o if d > 0 else b.c > b.o)), None)
        if ob is None:
            self._n_none[sc] += 1
            return None, None
        after = [b for b in self._buf if b.idx > ob.idx]  # (ob, c], c included
        scores = [b.disp for b in after if not math.isnan(b.disp)]
        disp = max(scores) if scores else None
        fvg_left = any(b.fvg_dir == d for b in after)
        types = self._liquidity(sc, d, ob)
        eid = f"{self.name}:{self.tf}:{sc}:{brk.known_at.isoformat()}"
        top, bottom = ob.h, ob.l
        st, touched, mitigated, dead = self._replay(d, top, bottom, after)
        ev = Event(
            event_id=eid, type="order_block", direction=d, tf=self.tf, known_at=brk.known_at, anchor_at=ob.ts,
            top=top, bottom=bottom,
            attrs={"scale": sc, "break_type": brk.type, "break_event_id": brk.event_id, "break_idx": c, "ob_idx": ob.idx,
                   "bars_back": c - ob.idx, "swing_anchor_at": brk.attrs["level_pivot_at"],
                   "body_top": max(ob.o, ob.c), "body_bottom": min(ob.o, ob.c),
                   "height_atr": (top - bottom) / atr if atr else None, "disp_score": disp, "fvg_left": fvg_left,
                   "liquidity_taken": bool(types), "liquidity_types": tuple(types)},
            state=st)
        o = None if dead else _OB(eid, d, top, bottom, c, disp, fvg_left, bool(types), touched, mitigated)
        return ev, o

    @staticmethod
    def _replay(d: int, top: float, bottom: float, bars: list[_Bar]) -> tuple[dict, bool, bool, bool]:
        """Initial state from the bars in (ob, c]: (state dict, touched, mitigated, invalidated-at-birth)."""
        st: dict[str, Any] = {"touched_at": None, "mitigated_close_at": None, "invalidated_at": None, "ended_at": None}
        for b in bars:
            if st["touched_at"] is None and ((b.bid_l <= top) if d > 0 else (b.ask_h >= bottom)):
                st["touched_at"] = b.ts
            if st["mitigated_close_at"] is None and bottom <= b.c <= top:
                st["mitigated_close_at"] = b.ts
            if (b.c < bottom) if d > 0 else (b.c > top):
                st["invalidated_at"] = st["ended_at"] = b.ts
                break
        return st, st["touched_at"] is not None, st["mitigated_close_at"] is not None, st["ended_at"] is not None

    # ------------------------------------------------------------------ mitigation state
    def _track(self, bar: Bar, ts: Any) -> list[StateUpdate]:
        ups: list[StateUpdate] = []
        for sc, book in self._active.items():
            keep: list[_OB] = []
            for o in book:
                ch: dict[str, Any] = {}
                bull = o.direction > 0
                if not o.touched and ((bar["bid_l"] <= o.top) if bull else (bar["ask_h"] >= o.bottom)):
                    o.touched, ch["touched_at"] = True, ts
                if not o.mitigated and o.bottom <= bar["mid_c"] <= o.top:
                    o.mitigated, ch["mitigated_close_at"] = True, ts
                if (bar["mid_c"] < o.bottom) if bull else (bar["mid_c"] > o.top):
                    ch["invalidated_at"] = ch["ended_at"] = ts
                elif self._idx - o.born_idx >= self.max_age:
                    ch["expired_at"] = ch["ended_at"] = ts
                if ch:
                    ups.append(StateUpdate(o.event_id, ts, ch))
                if "ended_at" not in ch:
                    keep.append(o)
            while len(keep) > self.max_active:
                old = keep.pop(0)
                ups.append(StateUpdate(old.event_id, ts, {"untracked_at": ts, "ended_at": ts}))
            self._active[sc] = keep
        return ups

    # ------------------------------------------------------------------ features
    def _features(self, sc: str, close: float, atr: float | None, new_dir: int, none_now: bool) -> dict:
        p = f"ob_{sc}_"
        book = self._active[sc]
        f: dict[str, Any] = {
            p + "new": new_dir, p + "no_candle": int(none_now), p + "n_no_candle": self._n_none[sc],
            p + "n_bull": sum(o.direction > 0 for o in book), p + "n_bear": sum(o.direction < 0 for o in book),
            p + "inside": int(any(o.bottom <= close <= o.top for o in book)),
            p + "n_near": sum(abs(o.dist(close)) <= self.near_atr * atr for o in book) if atr else _NAN,
        }
        for d, name in _SIDES:
            o = min((x for x in reversed(book) if x.direction == d), key=lambda x: abs(x.dist(close)), default=None)
            q = p + name + "_"
            f.update({q + k: _NAN for k in ("dist_atr", "dist_pips", "age", "disp_score", "fvg_left", "liq_taken", "touched")})
            if o is not None:
                f.update({q + "dist_pips": o.dist(close) / self.pip, q + "age": self._idx - o.born_idx,
                          q + "disp_score": _NAN if o.disp_score is None else o.disp_score,
                          q + "fvg_left": int(o.fvg_left), q + "liq_taken": int(o.liq), q + "touched": int(o.touched)})
                if atr:
                    f[q + "dist_atr"] = o.dist(close) / atr
        return f

    # ------------------------------------------------------------------ step
    def _step(self, bar: Bar) -> Step:
        self._idx += 1
        ts = bar["ts_close"]
        atr_prev = self._atr.value  # ATR[t-1]: read BEFORE this bar is fed
        atr = atr_prev if atr_prev is not None and atr_prev > 0 else None
        ms = self._ms.update(bar)
        fv = self._fvg.update(bar)
        if self._reg is not None:
            self._reg.update(bar)
        updates = self._track(bar, ts)  # OBs born on earlier bars only
        self._buf.append(_Bar(self._idx, ts, bar["mid_o"], bar["mid_h"], bar["mid_l"], bar["mid_c"], bar["bid_l"],
                              bar["ask_h"], ms.features["disp_score"], fv.events[0].direction if fv.events else 0))
        events: list[Event] = []
        new_dir = {s: 0 for s in self.scales}
        none_now = {s: False for s in self.scales}
        for brk in ms.events:
            sc = brk.attrs["scale"]
            if sc not in self._active:
                continue
            ev, ob = self._build(brk, atr)
            if ev is None:
                none_now[sc] = True
                continue
            events.append(ev)
            if ob is not None:
                self._active[sc].append(ob)
            new_dir[sc] = ev.direction
        feats: dict[str, Any] = {}
        for sc in self.scales:
            feats.update(self._features(sc, bar["mid_c"], atr, new_dir[sc], none_now[sc]))
        self._atr.update(bar["mid_h"], bar["mid_l"], bar["mid_c"])  # after all reads
        return Step(events=tuple(events), state_updates=tuple(updates), features=feats)
