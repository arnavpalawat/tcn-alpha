"""D4 displacement (docs/smc-spec.md §4), incremental and causal. Mid prices.

  disp(t)       body >= m*ATR[t-1] and body/range >= r        (direction = sign(close-open))
  disp_score(t) body / ATR[t-1]                                (continuous, unsigned)
  disp_move(t)  run of same-direction bars ending at t, at most j bars, whose bodies sum >= M*ATR[t-1],
                OR the optional `fvg_hook(bar)` says an FVG formed in the last j bars (hook for P1.D2)

Choices the spec leaves open: M default 2.0; "same-direction bodies over last j bars" is read as the
trailing consecutive run (direction of bar t); spread flag = spread above the p90 of the PRIOR
`spread_window` bars (current bar excluded, needs >= spread_min_periods); the flag annotates, it does
not suppress. During ATR warmup (first n bars) nothing fires and score is NaN.
"""

from __future__ import annotations

import bisect
import math
from collections import deque
from collections.abc import Callable

from tcn_alpha.smc.core import Bar, Detector, Event, Step
from tcn_alpha.smc.indicators import ATR


class Displacement(Detector):
    name = "displacement"

    def __init__(self, tf: str, *, m: float = 1.5, r: float = 0.6, j: int = 3, move_mult: float = 2.0,
                 atr_n: int = 14, spread_col: str = "spread_mean", spread_q: float = 0.9,
                 spread_window: int = 500, spread_min_periods: int = 50,
                 fvg_hook: Callable[[Bar], bool] | None = None) -> None:
        super().__init__(tf)
        self.m, self.r, self.j, self.move_mult = m, r, j, move_mult
        self.spread_col, self.spread_q = spread_col, spread_q
        self.spread_window, self.spread_min = spread_window, spread_min_periods
        self.fvg_hook = fvg_hook
        self._atr = ATR(atr_n)
        self._signed_bodies: deque[float] = deque(maxlen=j)
        self._spreads: deque[float] = deque()
        self._sorted: list[float] = []

    def _spread_flag(self, spread: float) -> bool:
        flag = False
        if len(self._sorted) >= self.spread_min:
            k = math.ceil(self.spread_q * len(self._sorted)) - 1
            flag = spread > self._sorted[k]
        self._spreads.append(spread)
        bisect.insort(self._sorted, spread)
        if len(self._spreads) > self.spread_window:
            old = self._spreads.popleft()
            del self._sorted[bisect.bisect_left(self._sorted, old)]
        return flag

    def _step(self, bar: Bar) -> Step:
        o, h, l, c = bar["mid_o"], bar["mid_h"], bar["mid_l"], bar["mid_c"]
        atr_prev = self._atr.value  # ATR[t-1]: read BEFORE this bar is fed
        spread_flag = self._spread_flag(bar[self.spread_col])
        signed = c - o
        body, rng = abs(signed), h - l
        direction = (signed > 0) - (signed < 0)
        self._signed_bodies.append(signed)

        usable = atr_prev is not None and atr_prev > 0
        score = body / atr_prev if usable else math.nan
        disp = bool(usable and direction != 0 and rng > 0 and body >= self.m * atr_prev and body / rng >= self.r)

        run = 0.0
        for s in reversed(self._signed_bodies):
            if direction == 0 or (s > 0) != (direction > 0) or s == 0:
                break
            run += abs(s)
        move = bool(usable and direction != 0 and run >= self.move_mult * atr_prev)
        if self.fvg_hook is not None and self.fvg_hook(bar):
            move = True

        self._atr.update(h, l, c)  # after all reads
        ts = bar["ts_close"]
        events = ()
        if disp:
            events = (Event(
                event_id=f"{self.name}:{self.tf}:{ts.isoformat()}", type="displacement", direction=direction, tf=self.tf,
                known_at=ts, anchor_at=ts, top=h, bottom=l,
                attrs={"score": score, "body_range": body / rng, "atr_prev": atr_prev, "spread_flag": spread_flag},
            ),)
        return Step(events=events, features={
            "disp": int(disp), "disp_dir": direction if disp else 0, "disp_score": score,
            "disp_move": int(move), "spread_flag": int(spread_flag),
        })
