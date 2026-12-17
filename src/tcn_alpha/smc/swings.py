"""D1 swing pivots (docs/smc-spec.md §4), incremental and causal. Mid prices (d-e3d1).

At the close of bar t the candidate is c = t - n:
  swing high: high[c] >  max(high[c-n .. c-1])  and  high[c] >= max(high[c+1 .. t])
  swing low : low[c]  <  min(low[c-n .. c-1])   and  low[c]  <= min(low[c+1 .. t])
known_at = t, anchor_at = ts_close of bar c, price = high[c] / low[c]. The lag is exactly n bars; an
event is never emitted at its anchor bar. "Previous bar" means the previous row (gaps are not filled).

Design choices
- ONE detector, both scales in a single pass (n_int=3, n_ext=15 on M5, per d-442d). The scales share one
  ATR and one bar counter, so the feature row is a single consistent snapshot and a consumer (P1.C2) wires
  one object. Each scale keeps its own window and pivot history; they do not influence each other.
- NO alternation filter. Two same-type pivots in a row are both real confirmed pivots; dropping or
  superseding one would discard information the structure/liquidity detectors may want. Alternation is
  exposed instead as features (`last_type`, `same_run`), so nothing is ever deleted or moved.
- For P1.C2 each pivot event carries `prev_opposite_*` (the latest confirmed opposite pivot strictly
  before this pivot's anchor) and `prev_same_*`. For a swing high that opposite pivot is the "protected
  low" (the low that produced the high); for a swing low it is the protected high.

Event: type "swing_high"/"swing_low", direction +1/-1, point `price`, id
`swing:{tf}:{scale}:{high|low}:{anchor_ts}` (unique: one pivot per scale/type/anchor).
attrs: scale ("int"/"ext"), n, anchor_idx (0-based row index of the pivot bar), bars_lag (== n),
       prev_opposite_{id,anchor_at,price} and prev_same_{id,anchor_at,price} (None if none yet).
Features, per scale s in {int, ext}: swing_{s}_last_high, _last_low (NaN until one exists),
  _bars_since_high, _bars_since_low (rows since the pivot's ANCHOR bar; NaN if none),
  _dist_high_atr = (last_high - close)/ATR[t-1], _dist_low_atr = (close - last_low)/ATR[t-1] (NaN when
  no pivot or ATR unavailable), _n_confirmed, _last_type (+1 high, -1 low, 0 none),
  _same_run (length of the trailing run of same-type pivots).
"""

from __future__ import annotations

import datetime as dt
import math
from collections import deque
from dataclasses import dataclass, field

from tcn_alpha.smc.core import Bar, Detector, Event, Step
from tcn_alpha.smc.indicators import ATR

_NAN = math.nan


@dataclass(frozen=True)
class Pivot:
    event_id: str
    kind: int  # +1 high, -1 low
    anchor_at: dt.datetime
    anchor_idx: int
    price: float


@dataclass
class _Scale:
    name: str
    n: int
    win: deque = field(default_factory=deque)  # (high, low, ts, idx) of the last 2n+1 bars
    pivots: list[Pivot] = field(default_factory=list)
    last: dict[int, Pivot] = field(default_factory=dict)
    same_run: int = 0


class SwingPivots(Detector):
    name = "swing"

    def __init__(self, tf: str, *, n_int: int = 3, n_ext: int = 15, atr_n: int = 14) -> None:
        super().__init__(tf)
        if n_int < 1 or n_ext < 1:
            raise ValueError("n_int and n_ext must be >= 1")
        self.scales = (_Scale("int", n_int), _Scale("ext", n_ext))
        self._atr = ATR(atr_n)
        self._idx = -1

    def pivots(self, scale: str) -> tuple[Pivot, ...]:
        """Confirmed pivots so far for `scale` ("int"/"ext"), in confirmation order."""
        return tuple(next(s for s in self.scales if s.name == scale).pivots)

    def _confirm(self, sc: _Scale, ts: dt.datetime) -> list[Event]:
        n = sc.n
        if len(sc.win) < 2 * n + 1:
            return []
        w = list(sc.win)
        ch, cl, cts, cidx = w[n]
        found = []
        if ch > max(b[0] for b in w[:n]) and ch >= max(b[0] for b in w[n + 1:]):
            found.append((1, ch))
        if cl < min(b[1] for b in w[:n]) and cl <= min(b[1] for b in w[n + 1:]):
            found.append((-1, cl))
        events, new = [], []
        for kind, price in found:  # both read pre-update history, so a same-bar high/low are not each other's prev
            eid = f"{self.name}:{self.tf}:{sc.name}:{'high' if kind > 0 else 'low'}:{cts.isoformat()}"
            po, ps = sc.last.get(-kind), sc.last.get(kind)
            ref = lambda p, k: {f"prev_{k}_id": p.event_id if p else None,
                                f"prev_{k}_anchor_at": p.anchor_at.isoformat() if p else None,
                                f"prev_{k}_price": p.price if p else None}
            events.append(Event(
                event_id=eid, type="swing_high" if kind > 0 else "swing_low", direction=kind, tf=self.tf,
                known_at=ts, anchor_at=cts, price=price,
                attrs={"scale": sc.name, "n": n, "anchor_idx": cidx, "bars_lag": self._idx - cidx,
                       **ref(po, "opposite"), **ref(ps, "same")}))
            new.append(Pivot(eid, kind, cts, cidx, price))
        for p in new:
            sc.same_run = sc.same_run + 1 if sc.pivots and sc.pivots[-1].kind == p.kind else 1
            sc.pivots.append(p)
            sc.last[p.kind] = p
        return events

    def _features(self, sc: _Scale, close: float, atr: float | None) -> dict:
        s, f = sc.name, {}
        ok = atr is not None and atr > 0
        for kind, side in ((1, "high"), (-1, "low")):
            p = sc.last.get(kind)
            f[f"swing_{s}_last_{side}"] = p.price if p else _NAN
            f[f"swing_{s}_bars_since_{side}"] = self._idx - p.anchor_idx if p else _NAN
            d = (p.price - close) if p and kind > 0 else (close - p.price) if p else 0.0
            f[f"swing_{s}_dist_{side}_atr"] = d / atr if p and ok else _NAN
        f[f"swing_{s}_n_confirmed"] = len(sc.pivots)
        f[f"swing_{s}_last_type"] = sc.pivots[-1].kind if sc.pivots else 0
        f[f"swing_{s}_same_run"] = sc.same_run
        return f

    def _step(self, bar: Bar) -> Step:
        self._idx += 1
        ts, close = bar["ts_close"], bar["mid_c"]
        atr_prev = self._atr.value  # ATR[t-1]: read BEFORE this bar is fed
        events: list[Event] = []
        feats: dict = {}
        for sc in self.scales:
            sc.win.append((bar["mid_h"], bar["mid_l"], ts, self._idx))
            if len(sc.win) > 2 * sc.n + 1:
                sc.win.popleft()
            events += self._confirm(sc, ts)
            feats.update(self._features(sc, close, atr_prev))
        self._atr.update(bar["mid_h"], bar["mid_l"], close)  # after all reads
        return Step(events=tuple(events), features=feats)
