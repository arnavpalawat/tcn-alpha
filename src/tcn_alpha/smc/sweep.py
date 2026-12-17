"""D7 sweep vs breakout (docs/smc-spec.md §4 D7): delayed-confirmation class, live-safe features.

Level sources run in LOCKSTEP inside this detector: each `update(bar)` first steps the given `LevelRegistry`
and/or `EqualLevels` (None/None builds a default registry AND EqualLevels), then reads their output. Levels come
from their `liq_level` events (price, side, level_type, group; EQ growth `level` updates are folded). A breach
is NOT re-detected: it is exactly the source's StateUpdate {swept_kind: "breach"} at this bar, so the eps rule
and ask/bid side (D3) live in one place. Each level breaches at most once (the source marks it swept).
`groups=` (e.g. {"swing", "eq"}) restricts which level groups are tracked. Default = DEFAULT_GROUPS = every registry
group + "eq" EXCEPT "placebo" (placebo is for ablation only: pass groups including "placebo" or build a separate
ablation instance). The default registry/EqualLevels this detector builds receive its pip, atr_n, spread_col, n_int,
n_ext, so breach eps and penetration_atr use one ATR; a caller-supplied source keeps its own parameters.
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

DEDUPE: several levels can sit at one price (every ext swing pivot is also an int pivot, EQ groups coincide with
their swing members, round/period levels can coincide). Breaches on the SAME bar, SAME side whose prices lie within
tol = 0.05 pip of the cluster's lowest-sorted member (finer than the 0.1-pip EURUSD quote tick: it merges identical
quotes and float noise, never distinct ticks) are ONE sweep_breach event. Precedence for the primary level:
eq > period (pd/pw/pm) > session (asia/london/nyam) > swing ext > swing int > round > placebo; ties by level id.
The event id is `swp:{tf}:{primary level id}`, a pure function of data known at t (stable under truncation, T1);
the cluster price is the primary's price; the resolution StateUpdate targets this one event.

Event (at the breach bar t): type "sweep_breach", point `price` = L (primary level price), anchor_at = known_at = t. direction = side of the breach: +1 = price went ABOVE a BSL, -1 = BELOW an SSL (the
reversal a sweep implies is -direction). attrs: level_ids, level_types, groups, scales (tuples, all merged sources, in precedence order; scale None for
non-swing/EQ-less levels), primary_level_id/_level_type/_group/_scale, n_levels, level_id/level_type/group (aliases
of the primary_* fields, kept because suite.sweep_class_rates reads attrs["group"]), side, penetration_atr
(ask_h - L for BSL, L - bid_l for SSL, over ATR[t-1]; NaN if ATR unavailable), penetration_pips, close_beyond
(bool, known at t), N. state (initial): {resolved_class, bars_beyond, resolved_at, ended_at: None}.
StateUpdate at the resolution bar (wick: the same bar as the event): {resolved_class, bars_beyond, resolved_at,
ended_at}. THE RESOLVED CLASS IS A DELAYED TRAINING TARGET: join it on that update's known_at, never as a feature.

Features (prefix swp_, window k bars incl. t; use only bars <= t and NEVER a resolved class; NaN if none):
  swp_n_breach_{bsl|ssl}_k       merged breaches (each price once) within the last k bars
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
from tcn_alpha.smc.registry import GROUPS, LevelRegistry

_NAN = math.nan
BSL, SSL = "BSL", "SSL"
DEFAULT_GROUPS = frozenset(g for g in GROUPS if g != "placebo") | {"eq"}
_GROUP_RANK = {"eq": 0, "pd": 1, "pw": 1, "pm": 1, "asia": 2, "london": 2, "nyam": 2, "round": 5, "placebo": 6}


def _rank(group: str, scale: str | None) -> int:
    if group == "swing":
        return 3 if scale == "ext" else 4
    return _GROUP_RANK.get(group, 7)


@dataclass
class _Lv:
    lid: str
    price: float
    side: str
    level_type: str
    group: str
    scale: str | None

    @property
    def key(self) -> tuple:
        return (_rank(self.group, self.scale), self.lid)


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
                 spread_col: str = "spread_mean", n_int: int = 3, n_ext: int = 15,
                 groups: Iterable[str] | None = None) -> None:
        super().__init__(tf)
        if N < 1 or k < 1:
            raise ValueError("N and k must be >= 1")
        if registry is None and equal_levels is None:
            registry = LevelRegistry(tf, pip=pip, atr_n=atr_n, spread_col=spread_col, swings="own", n_int=n_int, n_ext=n_ext)
            equal_levels = EqualLevels(tf, pip=pip, spread_col=spread_col, n_int=n_int, n_ext=n_ext, atr_n=atr_n)
        self.N, self.k, self.pip = N, k, pip
        self._tol = 0.05 * pip
        self._groups = DEFAULT_GROUPS if groups is None else frozenset(groups)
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

    def _read_sources(self, bar: Bar) -> list[list[_Lv]]:
        """Step every source in lockstep; fold level events/updates; return breached levels merged into clusters
        (same side, price within tol), each sorted by precedence (primary first); clusters ordered by (side, primary)."""
        breached: list[str] = []
        for src in self._sources:
            st = src.update(bar)
            for e in st.events:
                if e.type == "liq_level" and e.attrs["group"] in self._groups:
                    self._lv[e.event_id] = _Lv(e.event_id, e.price, e.attrs["side"], e.attrs["level_type"],
                                               e.attrs["group"], e.attrs.get("scale"))
            for u in st.state_updates:
                lv = self._lv.get(u.event_id)
                if lv is None:
                    continue
                if "level" in u.changes:
                    lv.price = u.changes["level"]
                if u.changes.get("swept_kind") == "breach":
                    breached.append(u.event_id)
        out: list[list[_Lv]] = []
        for side in (BSL, SSL):
            lvs = sorted((self._lv[i] for i in breached if self._lv[i].side == side), key=lambda v: (v.price, *v.key))
            cl: list[_Lv] = []
            for v in lvs:
                if cl and v.price - cl[0].price > self._tol:
                    out.append(sorted(cl, key=lambda x: x.key))
                    cl = []
                cl.append(v)
            if cl:
                out.append(sorted(cl, key=lambda x: x.key))
        return sorted(out, key=lambda c: (c[0].side, c[0].key))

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
        for cl in self._read_sources(bar):
            lv = cl[0]  # primary
            bsl = lv.side == BSL
            pen = (bar["ask_h"] - lv.price) if bsl else (lv.price - bar["bid_l"])
            pen_atr = pen / atr if atr else _NAN
            beyond = not self._inside(lv.side, close, lv.price)
            sid = f"{self.name}:{self.tf}:{lv.lid}"
            br = _Br(sid, self._idx, lv.side, lv.price, pen_atr, beyond)
            events.append(Event(
                event_id=sid, type="sweep_breach", direction=1 if bsl else -1, tf=self.tf, known_at=ts, anchor_at=ts,
                price=lv.price, attrs={"level_ids": tuple(v.lid for v in cl), "level_types": tuple(v.level_type for v in cl),
                                       "groups": tuple(v.group for v in cl), "scales": tuple(v.scale for v in cl),
                                       "primary_level_id": lv.lid, "primary_level_type": lv.level_type,
                                       "primary_group": lv.group, "primary_scale": lv.scale, "n_levels": len(cl),
                                       "level_id": lv.lid, "level_type": lv.level_type, "group": lv.group,
                                       "side": lv.side, "penetration_atr": pen_atr, "penetration_pips": pen / self.pip,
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
