"""D8 fair value gap with running fill state (docs/smc-spec.md §4 D8, §7), incremental and causal.

Geometry (MID prices, decision d-e3d1), evaluated at the close of candle 3 (bar t):
  bull FVG  mid_l[t] > mid_h[t-2]   zone [mid_h[t-2], mid_l[t]]
  bear FVG  mid_h[t] < mid_l[t-2]   zone [mid_h[t],   mid_l[t-2]]
  known_at = ts_close[t]. anchor_at = ts_close[t-1], the MIDDLE candle (the impulse that created the
  imbalance). It is informational only (spec §1): features and joins use known_at.
  Size filter: height >= k*ATR[t-1] and height >= q*median_spread. ATR[t-1] is read BEFORE bar t is fed, like
  every other detector (spec §1 own-event rule; USER DECISION #4 supersedes spec §4 D8's "ATR[t]"). The
  comparison carries a 1e-9 relative tolerance so exact multiples survive float noise.
  FOLLOW-UP: spec wants the median spread BY TIME OF DAY; that profile does not exist yet, so this uses
  a causal rolling median of `spread_col` over the last `spread_window` bars INCLUDING bar t.

Fill state (bars strictly after known_at only); touches/fills use the EXECUTABLE side (d-e3d1, spec §7):
  bull gap: price falls into it, a buyer's limit fills on the ASK  -> ask_l (wick)
  bear gap: price rises into it, a seller's limit fills on the BID -> bid_h (wick)
  touched_at  (+penetration)  wick enters the zone (bull ask_l <= top; bear bid_h >= bottom)    [d-0702]
  half_at     wick reaches CE, the 50% midpoint
  filled_at   wick reaches the far edge (bull ask_l <= bottom; bear bid_h >= top)
  invalidated_at  MID close through the far edge (bull mid_c < bottom; bear mid_c > top), like order blocks
                  (USER DECISION #7). It is decided on the mid close, NOT the bid/ask close.
  wick_broken_at  extra wick-break variant: executable wick STRICTLY beyond the far edge.
  Each of touched_at/half_at/filled_at/wick_broken_at is recorded once (first bar).
A wick fill does NOT end tracking (USER DECISION #5): the gap stays tracked until the first mid close through
the far edge, so invalidated_at is actually recorded. ended_at = invalidated_at, or the cap's untracked_at.
"Active" (fvg_active_* and the nearest-gap features) = tracked = not invalidated and not untracked, so a
wick-filled gap stays active until it is closed through; this matches order blocks (active = not invalidated).
No merging: every gap is its own event and nothing about an emitted gap changes except via StateUpdate.
Gaps are untracked (oldest first, `{untracked_at, ended_at}` update) when more than `max_active` are live.
"""

from __future__ import annotations

import bisect
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from tcn_alpha.smc.core import Bar, Detector, Event, StateUpdate, Step
from tcn_alpha.smc.indicators import ATR

_TOL = 1e-9


@dataclass
class _Gap:
    event_id: str
    direction: int
    top: float
    bottom: float
    size_atr: float
    size_spread: float
    born_idx: int
    touched: bool = False
    half: bool = False
    filled: bool = False
    wick_broken: bool = False
    max_pen: float = 0.0  # running max of the clipped penetration fraction

    @property
    def height(self) -> float:
        return self.top - self.bottom


class FVG(Detector):
    name = "fvg"

    def __init__(self, tf: str, *, k: float = 0.25, q: float = 3.0, atr_n: int = 14, spread_col: str = "spread_mean",
                 spread_window: int = 500, spread_min_periods: int = 50, max_active: int = 20) -> None:
        super().__init__(tf)
        if max_active < 1:
            raise ValueError("max_active must be >= 1")
        self._params = dict(k=k, q=q, atr_n=atr_n, spread_col=spread_col, spread_window=spread_window,
                            spread_min_periods=spread_min_periods, max_active=max_active)
        self.k, self.q, self.spread_col, self.max_active = k, q, spread_col, max_active
        self.spread_window, self.spread_min = spread_window, spread_min_periods
        self._atr = ATR(atr_n)
        self._spreads: deque[float] = deque()
        self._sorted: list[float] = []
        self._prev: deque[tuple] = deque(maxlen=2)  # (ts_close, mid_h, mid_l) of t-2, t-1
        self._active: list[_Gap] = []
        self._i = -1

    # -- hook adapter for Displacement(fvg_hook=...)
    def as_hook(self, window: int = 3) -> Callable[[Bar], bool]:
        """Callable `hook(bar) -> bool` for `Displacement(fvg_hook=...)`: True when a gap that survived the
        size filter formed within the last `window` bars (including this one; use the same value as the
        displacement `j`). It owns a FRESH FVG with this detector's parameters, so it never double-feeds
        `self`; it must see every bar once, in order, which Displacement guarantees."""
        det = FVG(self.tf, **self._params)
        recent: deque[int] = deque(maxlen=window)

        def hook(bar: Bar) -> bool:
            recent.append(1 if det.update(bar).events else 0)
            return any(recent)

        return hook

    def _median_spread(self) -> float | None:
        n = len(self._sorted)
        if n < max(1, self.spread_min):
            return None
        mid = n // 2
        return self._sorted[mid] if n % 2 else 0.5 * (self._sorted[mid - 1] + self._sorted[mid])

    def _push_spread(self, s: float) -> None:
        self._spreads.append(s)
        bisect.insort(self._sorted, s)
        if len(self._spreads) > self.spread_window:
            old = self._spreads.popleft()
            del self._sorted[bisect.bisect_left(self._sorted, old)]

    def _fill(self, g: _Gap, bar: Bar, ts) -> tuple[dict, bool]:
        """Advance gap g with this (post-known_at) bar. Returns (changes, ended); ended only on a mid close through."""
        if g.direction > 0:  # bull: buyer limit, ASK side, price falls into [bottom, top]
            reach = bar["ask_l"]
            pen_raw = g.top - reach
            full = reach <= g.bottom
            half = reach <= g.bottom + 0.5 * g.height
            entered = reach <= g.top
            inval = bar["mid_c"] < g.bottom
            wick_broke = reach < g.bottom
        else:  # bear: seller limit, BID side, price rises into [bottom, top]
            reach = bar["bid_h"]
            pen_raw = reach - g.bottom
            full = reach >= g.top
            half = reach >= g.bottom + 0.5 * g.height
            entered = reach >= g.bottom
            inval = bar["mid_c"] > g.top
            wick_broke = reach > g.top
        g.max_pen = max(g.max_pen, min(1.0, max(0.0, pen_raw / g.height)))
        ch: dict = {}
        if entered and not g.touched:
            g.touched = True
            ch["touched_at"] = ts
            ch["penetration"] = min(1.0, max(0.0, pen_raw / g.height))
        if half and not g.half:
            g.half = True
            ch["half_at"] = ts
        if full and not g.filled:
            g.filled = True
            ch["filled_at"] = ts
        if wick_broke and not g.wick_broken:
            g.wick_broken = True
            ch["wick_broken_at"] = ts
        if inval:
            ch["invalidated_at"] = ch["ended_at"] = ts
        return ch, inval

    def _step(self, bar: Bar) -> Step:
        self._i += 1
        ts = bar["ts_close"]
        h, l, c = bar["mid_h"], bar["mid_l"], bar["mid_c"]
        updates: list[StateUpdate] = []

        # 1) fill state for gaps known BEFORE this bar (executable side)
        still: list[_Gap] = []
        for g in self._active:
            ch, ended = self._fill(g, bar, ts)
            if ch:
                updates.append(StateUpdate(g.event_id, ts, ch))
            if not ended:
                still.append(g)
        self._active = still

        # 2) indicators: ATR[t-1] is read BEFORE bar t is fed
        atr = self._atr.value
        self._atr.update(h, l, c)
        self._push_spread(bar[self.spread_col])
        spread_med = self._median_spread()

        # 3) detect a new gap at candle 3
        events: tuple[Event, ...] = ()
        new_dir = 0
        if len(self._prev) == 2 and atr is not None and atr > 0 and spread_med is not None:
            (_, h2, l2), (ts1, _, _) = self._prev
            if l > h2:
                bottom, top, new_dir = h2, l, 1
            elif h < l2:
                bottom, top, new_dir = h, l2, -1
            if new_dir:
                height = top - bottom
                if height >= self.k * atr * (1 - _TOL) and height >= self.q * spread_med * (1 - _TOL):
                    size_spread = height / spread_med if spread_med > 0 else math.inf
                    g = _Gap(f"{self.name}:{self.tf}:{ts.isoformat()}", new_dir, top, bottom, height / atr,
                             size_spread, self._i)
                    self._active.append(g)
                    events = (Event(
                        event_id=g.event_id, type="fvg", direction=new_dir, tf=self.tf, known_at=ts, anchor_at=ts1,
                        top=top, bottom=bottom,
                        attrs={"height": height, "size_atr": g.size_atr, "size_spread": size_spread, "atr": atr,
                               "spread_median": spread_med, "ce": bottom + 0.5 * height},
                    ),)
                else:
                    new_dir = 0
        self._prev.append((ts, h, l))

        # 4) bound the registry: stop tracking the oldest gaps
        while len(self._active) > self.max_active:
            old = self._active.pop(0)
            updates.append(StateUpdate(old.event_id, ts, {"untracked_at": ts, "ended_at": ts}))

        return Step(events=events, state_updates=tuple(updates), features=self._features(bar, atr, new_dir))

    def _features(self, bar: Bar, atr: float | None, new_dir: int) -> dict:
        nan = math.nan
        f = {
            "fvg_active_bull": sum(g.direction > 0 for g in self._active),
            "fvg_active_bear": sum(g.direction < 0 for g in self._active),
            "fvg_nearest_dist_atr": nan, "fvg_nearest_size_atr": nan, "fvg_nearest_size_spread": nan,
            "fvg_nearest_age": nan, "fvg_nearest_pen": nan, "fvg_nearest_dir": 0,
            "fvg_new": int(new_dir != 0), "fvg_new_dir": new_dir,
        }
        if not self._active or atr is None or atr <= 0:
            return f
        c = bar["mid_c"]
        # nearest = smallest mid-close distance to the zone (0 inside); ties go to the most recent gap
        g = min(reversed(self._active), key=lambda g: max(g.bottom - c, c - g.top, 0.0))
        f.update({
            "fvg_nearest_dist_atr": max(g.bottom - c, c - g.top, 0.0) / atr,
            "fvg_nearest_size_atr": g.size_atr, "fvg_nearest_size_spread": g.size_spread,
            "fvg_nearest_age": self._i - g.born_idx,
            "fvg_nearest_pen": g.max_pen,
            "fvg_nearest_dir": g.direction,
        })
        return f
