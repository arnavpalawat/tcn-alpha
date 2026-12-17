"""D7 sweep vs breakout (docs/smc-spec.md §4 D7): delayed-confirmation class, live-safe features.

Level sources run in LOCKSTEP inside this detector: each `update(bar)` first steps the given `LevelRegistry`
and/or `EqualLevels` (None/None builds a default registry AND EqualLevels), then reads their output. Levels come
from their `liq_level` events (price, side, level_type, group; EQ growth `level` updates are folded). A breach
is NOT re-detected: it is exactly the source's StateUpdate {swept_kind: "breach"} at this bar, so the eps rule
and ask/bid side (D3) live in one place. Each level breaches at most once (the source marks it swept).
`groups=` (e.g. {"swing", "eq"}) restricts which level groups are tracked (default all, incl. placebo).
Pass `swings=` events to the registry if swing levels are wanted (an external SwingPivots instance must be
stepped by the caller BEFORE this detector's update).

Classification of a BSL breach at bar t (SSL mirrors) on the MID close (D2 close-based, D3 mid geometry; an
executable-side close would bias "beyond" by half a spread). "Back inside" = mid close <= L (BSL) / >= L (SSL);
the spec's failed-breakout `<` is read as the same boundary so the three classes partition. Bars = rows (gaps are
not filled).
  wick_sweep       close[t] back inside                                        resolved_at = t
  failed_breakout  close[t] beyond, first back-inside close at t+j, 1<=j<=N    resolved_at = t+j
  held_breakout    close[t] beyond and no back-inside close at t+1..t+N        resolved_at = t+N
bars_beyond = count of closes beyond L from t up to resolution: 0 (wick), j (failed), N+1 (held).
time_beyond (S5 resolution) is OUT OF SCOPE here: follow-up.

Event (at the breach bar t): type "sweep_breach", point `price` = L (level at breach), id `swp:{tf}:{level_id}`,
anchor_at = known_at = t. direction = side of the breach: +1 = price went ABOVE a BSL, -1 = BELOW an SSL (the
reversal a sweep implies is -direction). attrs: level_id, level_type, group, side, penetration_atr
(ask_h - L for BSL, L - bid_l for SSL, over ATR[t-1]; NaN if ATR unavailable), penetration_pips, close_beyond
(bool, known at t), N. state (initial): {resolved_class, bars_beyond, resolved_at, ended_at: None}.
StateUpdate at the resolution bar (wick: the same bar as the event): {resolved_class, bars_beyond, resolved_at,
ended_at}. THE RESOLVED CLASS IS A DELAYED TRAINING TARGET: join it on that update's known_at, never as a feature.

Features (prefix swp_, window k bars incl. t; use only bars <= t and NEVER a resolved class; NaN if none):
  swp_n_breach_{bsl|ssl}_k       levels breached within the last k bars
  swp_bars_since_breach_{bsl|ssl}  rows since the latest breach on that side
  swp_last_pen_atr_{bsl|ssl}     penetration_atr of that latest breach
  swp_last_close_beyond_{bsl|ssl}  1.0/0.0: did the breach bar itself close beyond (known at that bar)
  swp_n_beyond_{bsl|ssl}         of the levels breached in the last k bars, how many the CURRENT mid close is beyond
"""

from __future__ import annotations

import datetime as dt
import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

from tcn_alpha.smc.core import Bar, Detector, Event, StateUpdate, Step
from tcn_alpha.smc.equal_levels import EqualLevels
from tcn_alpha.smc.indicators import ATR
from tcn_alpha.smc.registry import LevelRegistry

_NAN = math.nan
BSL, SSL = "BSL", "SSL"


@dataclass
class _Lv:
    price: float
    side: str
    level_type: str
    group: str


@dataclass
class _Br:
    sweep_id: str
    idx: int
    side: str
    level: float
    pen_atr: float
    close_beyond: bool


class SweepDetector(Detector):
    name = "swp"

    def __init__(self, tf: str, N: int = 3, registry: LevelRegistry | None = None,
                 equal_levels: EqualLevels | None = None, *, k: int = 12, pip: float = 0.0001, atr_n: int = 14,
                 groups: Iterable[str] | None = None) -> None:
        super().__init__(tf)
        if N < 1 or k < 1:
            raise ValueError("N and k must be >= 1")
        if registry is None and equal_levels is None:
            registry, equal_levels = LevelRegistry(tf, pip=pip, swings="own"), EqualLevels(tf, pip=pip)
        self.N, self.k, self.pip = N, k, pip
        self._groups = None if groups is None else frozenset(groups)
        self._sources = [s for s in (registry, equal_levels) if s is not None]
        self._atr = ATR(atr_n)
        self._idx = -1
        self._lv: dict[str, _Lv] = {}
        self._pending: list[_Br] = []
        self._recent: deque[_Br] = deque()
        self._last: dict[str, _Br] = {}

    @staticmethod
    def _inside(side: str, close: float, level: float) -> bool:
        return close <= level if side == BSL else close >= level

    def _resolve(self, br: _Br, cls: str, bars_beyond: int, ts: dt.datetime) -> StateUpdate:
        return StateUpdate(br.sweep_id, ts, {"resolved_class": cls, "bars_beyond": bars_beyond, "resolved_at": ts, "ended_at": ts})

    def _read_sources(self, bar: Bar) -> list[str]:
        """Step every source in lockstep; fold level events/updates; return breached level ids (sorted)."""
        breached: list[str] = []
        for src in self._sources:
            st = src.update(bar)
            for e in st.events:
                if e.type == "liq_level" and (self._groups is None or e.attrs["group"] in self._groups):
                    self._lv[e.event_id] = _Lv(e.price, e.attrs["side"], e.attrs["level_type"], e.attrs["group"])
            for u in st.state_updates:
                lv = self._lv.get(u.event_id)
                if lv is None:
                    continue
                if "level" in u.changes:
                    lv.price = u.changes["level"]
                if u.changes.get("swept_kind") == "breach":
                    breached.append(u.event_id)
        return sorted(breached)

    def _step(self, bar: Bar) -> Step:
        self._idx += 1
        ts, close = bar["ts_close"], bar["mid_c"]
        atr = self._atr.value  # ATR[t-1]: read BEFORE this bar is fed
        atr = atr if atr is not None and atr > 0 else None
        events: list[Event] = []
        ups: list[StateUpdate] = []

        # 1. resolve breaches from EARLIER bars (these never include a breach opened at this bar)
        still: list[_Br] = []
        for br in self._pending:
            j = self._idx - br.idx
            if self._inside(br.side, close, br.level):
                ups.append(self._resolve(br, "failed_breakout", j, ts))
            elif j >= self.N:
                ups.append(self._resolve(br, "held_breakout", self.N + 1, ts))
            else:
                still.append(br)
        self._pending = still

        # 2. new breaches at t, classified on the mid close
        for lid in self._read_sources(bar):
            lv = self._lv[lid]
            bsl = lv.side == BSL
            pen = (bar["ask_h"] - lv.price) if bsl else (lv.price - bar["bid_l"])
            pen_atr = pen / atr if atr else _NAN
            beyond = not self._inside(lv.side, close, lv.price)
            sid = f"{self.name}:{self.tf}:{lid}"
            br = _Br(sid, self._idx, lv.side, lv.price, pen_atr, beyond)
            events.append(Event(
                event_id=sid, type="sweep_breach", direction=1 if bsl else -1, tf=self.tf, known_at=ts, anchor_at=ts,
                price=lv.price, attrs={"level_id": lid, "level_type": lv.level_type, "group": lv.group, "side": lv.side,
                                       "penetration_atr": pen_atr, "penetration_pips": pen / self.pip,
                                       "close_beyond": beyond, "N": self.N},
                state={"resolved_class": None, "bars_beyond": None, "resolved_at": None, "ended_at": None}))
            self._recent.append(br)
            self._last[lv.side] = br
            if beyond:
                self._pending.append(br)
            else:
                ups.append(self._resolve(br, "wick_sweep", 0, ts))

        # 3. live-safe features (no resolved class anywhere)
        while self._recent and self._recent[0].idx <= self._idx - self.k:
            self._recent.popleft()
        f: dict = {}
        for side in (BSL, SSL):
            s = side.lower()
            win = [b for b in self._recent if b.side == side]
            last = self._last.get(side)
            f[f"swp_n_breach_{s}_k"] = len(win)
            f[f"swp_bars_since_breach_{s}"] = self._idx - last.idx if last else _NAN
            f[f"swp_last_pen_atr_{s}"] = last.pen_atr if last else _NAN
            f[f"swp_last_close_beyond_{s}"] = float(last.close_beyond) if last else _NAN
            f[f"swp_n_beyond_{s}"] = sum(not self._inside(side, close, b.level) for b in win)
        self._atr.update(bar["mid_h"], bar["mid_l"], close)  # after all reads
        return Step(events=tuple(events), state_updates=tuple(ups), features=f)
