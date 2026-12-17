"""D6 EQH/EQL (equal highs / equal lows) groups (docs/smc-spec.md §4 D6), incremental, causal, append-only.

Source: confirmed swing pivots of ONE scale ("int"/"ext"), from an internal `SwingPivots` driven through its
public `update` in lockstep (same pattern as dealing_range). Pivots are never re-detected here.

Grouping (per side: swing highs -> EQH/BSL, swing lows -> EQL/SSL)
- A newly confirmed pivot (bar t) joins the NEAREST unswept group of its side if |p - level| <= c * ATR[t-1];
  otherwise it starts a new single-member group. Level = outermost member (max for EQH, min for EQL), and the
  tolerance is measured against the CURRENT level. No ATR yet -> no join. Groups only grow forward; a pivot is
  placed once, at its own confirmation bar, and history is never regrouped.
- A group is EMITTED at the first bar where it has >= 2 members whose anchors are >= s bars apart
  (max anchor_idx - min anchor_idx >= s). Normally that is the second member's known_at. If the second pivot is
  closer than s bars, it still joins (silently) and the group is emitted when a later member satisfies the span.
- Breach (D3, same eps rule as the registry): EQH: ask_h > level + eps; EQL: bid_l < level - eps with
  eps = max(0.1*ATR[t-1], spread_t + 0.2 pip). Tested on bars strictly after the group's last change. A swept
  group (emitted or not) accepts no more members.

Event: type "liq_level" (the SAME shape as LevelRegistry events, so consumers such as the sweep detector treat
registry and EQ levels uniformly), direction 0, point `price` = level at emission, id
`eq:{tf}:{scale}:{eqh|eql}:{first member anchor_at}`. anchor_at = latest member's anchor.
attrs: level_type "eqh"/"eql", group "eq", side BSL/SSL, scale, c, s, first_anchor_at (iso), n_members_at_emit,
       member_ids_at_emit. state (initial): {swept_at, swept_kind, level, n_members, members}.
StateUpdates (the only later change; the Event is never edited):
  growth  {level, n_members, members}   a pivot joined an emitted group (level = new outermost)
  breach  {swept_at, swept_kind: "breach", level}
`level` in state/updates is THE current level; Event.price is only the level at emission.
Features (prefix eq_, over EMITTED unswept groups; distance = level - close on mid, ATR = ATR[t-1]; NaN if none):
  eq_{bsl|ssl}_dist_pips, eq_{bsl|ssl}_dist_atr, eq_{bsl|ssl}_n_members, eq_{bsl|ssl}_age (bars since emitted),
  eq_n_within_1atr.
"""

from __future__ import annotations

import bisect
import datetime as dt
import math
from dataclasses import dataclass, field

from tcn_alpha.smc.core import Bar, Detector, Event, StateUpdate, Step
from tcn_alpha.smc.indicators import ATR
from tcn_alpha.smc.swings import SwingPivots

_NAN = math.nan
BSL, SSL = "BSL", "SSL"
_HI = "\U0010ffff"


def breach_eps(bar: Bar, atr: float | None, spread_col: str, pip: float) -> float:
    """Registry eps rule (spec D7): max(0.1*ATR[t-1], spread_t + 0.2 pip)."""
    return max(0.1 * atr if atr is not None and atr > 0 else 0.0, bar[spread_col] + 0.2 * pip)


class _Sorted:
    """Sorted (price, gid) list."""

    def __init__(self) -> None:
        self.px: list[tuple[float, str]] = []

    def add(self, price: float, gid: str) -> None:
        bisect.insort(self.px, (price, gid))

    def remove(self, price: float, gid: str) -> None:
        i = bisect.bisect_left(self.px, (price, gid))
        if i < len(self.px) and self.px[i] == (price, gid):
            del self.px[i]

    def pop_below(self, thr: float) -> list[tuple[float, str]]:  # BSL breach: level < thr
        i = bisect.bisect_left(self.px, (thr, ""))
        out, self.px = self.px[:i], self.px[i:]
        return out

    def pop_above(self, thr: float) -> list[tuple[float, str]]:  # SSL breach: level > thr
        i = bisect.bisect_right(self.px, (thr, _HI))
        out, self.px = self.px[i:], self.px[:i]
        return out

    def nearest(self, x: float) -> tuple[float, str] | None:
        if not self.px:
            return None
        i = bisect.bisect_left(self.px, (x, ""))
        return min(self.px[max(i - 1, 0):i + 1], key=lambda p: (abs(p[0] - x), p[1]))

    def count_within(self, x: float, r: float) -> int:
        return bisect.bisect_right(self.px, (x + r, _HI)) - bisect.bisect_left(self.px, (x - r, ""))


@dataclass
class _Member:
    event_id: str
    anchor_idx: int
    anchor_at: dt.datetime
    price: float


@dataclass
class _Group:
    gid: str
    kind: str  # "eqh" / "eql"
    side: str
    members: list[_Member] = field(default_factory=list)
    level: float = 0.0
    event_id: str | None = None  # set when emitted
    emit_idx: int = -1
    swept_at: dt.datetime | None = None


class EqualLevels(Detector):
    name = "eq"

    def __init__(self, tf: str, c: float = 0.15, s: int = 5, scale: str = "int", *, pip: float = 0.0001,
                 spread_col: str = "spread_mean", n_int: int = 3, n_ext: int = 15, atr_n: int = 14) -> None:
        super().__init__(tf)
        if scale not in ("int", "ext"):
            raise ValueError("scale must be 'int' or 'ext'")
        self.c, self.s, self.scale, self.pip, self.spread_col = c, s, scale, pip, spread_col
        self._sw = SwingPivots(tf, n_int=n_int, n_ext=n_ext, atr_n=atr_n)
        self._atr = ATR(atr_n)
        self._idx = -1
        self._groups: dict[str, _Group] = {}
        self._open = {BSL: _Sorted(), SSL: _Sorted()}  # all unswept groups (join candidates)
        self._live = {BSL: _Sorted(), SSL: _Sorted()}  # emitted unswept groups (features)

    def levels(self) -> list[dict]:
        """Current view of every EMITTED group (folded state; events themselves are immutable)."""
        return [{"event_id": g.event_id, "side": g.side, "level": g.level, "n_members": len(g.members),
                 "swept_at": g.swept_at, "age": self._idx - g.emit_idx} for g in self._groups.values() if g.event_id]

    def _breach(self, bar: Bar, ts: dt.datetime, atr: float | None) -> list[StateUpdate]:
        eps = breach_eps(bar, atr, self.spread_col, self.pip)
        gone = [(BSL, self._open[BSL].pop_below(bar["ask_h"] - eps)), (SSL, self._open[SSL].pop_above(bar["bid_l"] + eps))]
        ups = []
        for side, popped in gone:
            for _, gid in popped:
                g = self._groups[gid]
                g.swept_at = ts
                if g.event_id:
                    self._live[side].remove(g.level, gid)
                    ups.append(StateUpdate(g.event_id, ts, {"swept_at": ts, "swept_kind": "breach", "level": g.level}))
        return sorted(ups, key=lambda u: u.event_id)

    def _place(self, ev: Event, ts: dt.datetime, atr: float | None, out: list[Event], ups: list[StateUpdate]) -> None:
        hi = ev.direction > 0
        kind, side = ("eqh", BSL) if hi else ("eql", SSL)
        m = _Member(ev.event_id, ev.attrs["anchor_idx"], ev.anchor_at, ev.price)
        cand = self._open[side].nearest(m.price) if atr is not None and atr > 0 else None
        if cand is not None and abs(m.price - cand[0]) <= self.c * atr:
            g = self._groups[cand[1]]
            self._open[side].remove(g.level, g.gid)
            was_live = g.event_id is not None
            if was_live:
                self._live[side].remove(g.level, g.gid)
            g.members.append(m)
            g.level = max(g.level, m.price) if hi else min(g.level, m.price)
            self._open[side].add(g.level, g.gid)
            if was_live:
                self._live[side].add(g.level, g.gid)
                ups.append(StateUpdate(g.event_id, ts, {"level": g.level, "n_members": len(g.members),
                                                       "members": tuple(x.event_id for x in g.members)}))
        else:
            g = _Group(f"{kind}:{m.anchor_at.isoformat()}", kind, side, [m], m.price)
            self._groups[g.gid] = g
            self._open[side].add(g.level, g.gid)
        span = max(x.anchor_idx for x in g.members) - min(x.anchor_idx for x in g.members)
        if g.event_id is None and len(g.members) >= 2 and span >= self.s:
            g.event_id, g.emit_idx = f"{self.name}:{self.tf}:{self.scale}:{kind}:{g.gid.split(':', 1)[1]}", self._idx
            ids = tuple(x.event_id for x in g.members)
            out.append(Event(
                event_id=g.event_id, type="liq_level", direction=0, tf=self.tf, known_at=ts, anchor_at=m.anchor_at,
                price=g.level, attrs={"level_type": kind, "group": "eq", "side": side, "scale": self.scale, "c": self.c,
                                      "s": self.s, "first_anchor_at": g.members[0].anchor_at.isoformat(),
                                      "n_members_at_emit": len(ids), "member_ids_at_emit": ids},
                state={"swept_at": None, "swept_kind": None, "level": g.level, "n_members": len(ids), "members": ids}))
            self._live[side].add(g.level, g.gid)

    def _features(self, close: float, atr: float | None) -> dict:
        f: dict = {}
        n_in = 0
        for side in (BSL, SSL):
            n, k = self._live[side].nearest(close), side.lower()
            d = n[0] - close if n else _NAN
            f[f"eq_{k}_dist_pips"] = d / self.pip
            f[f"eq_{k}_dist_atr"] = d / atr if n and atr else _NAN
            g = self._groups[n[1]] if n else None
            f[f"eq_{k}_n_members"] = len(g.members) if g else _NAN
            f[f"eq_{k}_age"] = self._idx - g.emit_idx if g else _NAN
            if atr:
                n_in += self._live[side].count_within(close, atr)
        f["eq_n_within_1atr"] = n_in if atr else _NAN
        return f

    def _step(self, bar: Bar) -> Step:
        self._idx += 1
        ts, close = bar["ts_close"], bar["mid_c"]
        atr = self._atr.value  # ATR[t-1]: read BEFORE this bar is fed
        atr = atr if atr is not None and atr > 0 else None
        ups = self._breach(bar, ts, atr)  # against groups as of earlier bars only
        events: list[Event] = []
        for ev in self._sw.update(bar).events:
            if ev.attrs["scale"] == self.scale:
                self._place(ev, ts, atr, events, ups)
        f = self._features(close, atr)
        self._atr.update(bar["mid_h"], bar["mid_l"], close)  # after all reads
        return Step(events=tuple(events), state_updates=tuple(ups), features=f)
