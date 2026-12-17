"""D10 dealing range and continuous premium/discount position (docs/smc-spec.md §4 D10). Mid prices (d-e3d1).

No OTE bins and no premium/discount bins (d-309d): only continuous `pd_pos` and retracement depth.

Range
- [L, H] = [last confirmed swing low, last confirmed swing high] on `scale` ("ext" by default, d-442d;
  "int" is the parameterised alternative). Pivots come from an internal `SwingPivots` driven through its
  public `update`; pivots are not re-implemented here. Only CONFIRMED pivots enter the range (research/01
  trap #5): a pivot is usable from its `known_at` bar onward, never from its anchor bar.
- Pair choice: ALWAYS the latest high with the latest low (the literal D10 definition), not the latest
  H > L pair. If the latest pair is degenerate (H <= L, e.g. a newer low above an older high) the range is
  INVALID: features are NaN and no event fires until a new pivot restores H > L. Rationale: falling back to
  an older valid pair would silently measure price against a range the market has already left. An
  invalid spell also ends the previous range event (StateUpdate ended_at).
- Before both an H and an L exist the range is invalid in the same way.

Events: type "dealing_range", direction 0, `top`=H, `bottom`=L, one per change of the (H, L) pair while
valid. Id `dealing_range:{tf}:{scale}:{known_at}` (one per bar at most, even if a high and a low confirm
together). known_at = the confirmation bar; anchor_at = the later of the two pivot anchors.
attrs: scale, n, high_id/high_anchor_at/high_price, low_id/low_anchor_at/low_price.
When superseded (or the range becomes invalid) a StateUpdate {"ended_at": ts} is emitted on the previous
range event; that event is this detector's own output.

Leg (for leg_dir / retracement_depth): P = the later (by anchor) of the latest confirmed H and L. The
impulse leg ran from the opposite pivot O to P, so its size is H - L. The CURRENT leg starts at P and runs
the other way: after a high (P=H) leg_dir = -1 (retracing down), after a low leg_dir = +1. If H and L share
an anchor bar (outside bar), the order is unknowable: leg_dir = 0 and retracement_depth = NaN.
  retracement_depth = (H - min mid_low)/(H - L)   when leg_dir = -1
                    = (max mid_high - L)/(H - L)  when leg_dir = +1
where the min/max is the running extreme over the bars AFTER the latest pivot's PIVOT bar (exclusive) up to now
(inclusive), i.e. the whole current leg, including the n bars between the pivot and its confirmation. On a new
pivot the extremes are re-seeded from the last n+1 closed bars (a bounded buffer, all already closed, so still
causal; the pivot is only ever used from its confirmation bar on) and then run forward. Reset at every
confirmation. Unclipped: > 1 means the leg went beyond the impulse origin. Floored at 0.

Features (all prefixed dr_; NaN whenever the range is invalid unless noted), at close t:
  dr_pd_pos              (close - L)/(H - L), unclipped (outside 0..1 when the range is broken)
  dr_pd_pos_clipped      pd_pos clipped to [0, 1]
  dr_range_atr           (H - L)/ATR[t-1]          (NaN too while ATR is unavailable)
  dr_dist_eq_atr         (close - (H+L)/2)/ATR[t-1], signed (positive = premium side)
  dr_retracement_depth   see above
  dr_leg_dir             +1 / -1 / 0 (see above)
  dr_bars_since_range_change  rows since the bar the current range event was emitted (0 on that bar)
  dr_in_range            1.0 if L <= close <= H else 0.0
"""

from __future__ import annotations

import datetime as dt
import math
from collections import deque
from dataclasses import dataclass

from tcn_alpha.smc.core import Bar, Detector, Event, StateUpdate, Step
from tcn_alpha.smc.indicators import ATR
from tcn_alpha.smc.swings import SwingPivots

_NAN = math.nan
FEATURES = ("dr_pd_pos", "dr_pd_pos_clipped", "dr_range_atr", "dr_dist_eq_atr", "dr_retracement_depth",
            "dr_leg_dir", "dr_bars_since_range_change", "dr_in_range")


@dataclass(frozen=True)
class _Piv:
    event_id: str
    anchor_at: dt.datetime
    anchor_idx: int
    price: float


class DealingRange(Detector):
    name = "dealing_range"

    def __init__(self, tf: str, *, scale: str = "ext", n_int: int = 3, n_ext: int = 15, atr_n: int = 14) -> None:
        super().__init__(tf)
        if scale not in ("int", "ext"):
            raise ValueError("scale must be 'int' or 'ext'")
        self.scale = scale
        self._n = n_int if scale == "int" else n_ext
        self._sw = SwingPivots(tf, n_int=n_int, n_ext=n_ext, atr_n=atr_n)
        self._atr = ATR(atr_n)
        self._idx = -1
        self._hi: _Piv | None = None
        self._lo: _Piv | None = None
        self._key: tuple[str, str] | None = None  # (high id, low id) of the open range event
        self._open_id: str | None = None
        self._change_idx: int | None = None
        self._ext_hi = _NAN  # running extremes over the bars after the latest pivot's pivot bar
        self._ext_lo = _NAN
        self._recent: deque[tuple[int, float, float]] = deque(maxlen=self._n + 1)  # (idx, mid_h, mid_l), closed bars

    def _nan_features(self) -> dict:
        return {f: _NAN for f in FEATURES}

    def _step(self, bar: Bar) -> Step:
        self._idx += 1
        ts, close = bar["ts_close"], bar["mid_c"]
        atr = self._atr.value  # ATR[t-1], read before this bar is fed
        sw = self._sw.update(bar)
        self._recent.append((self._idx, bar["mid_h"], bar["mid_l"]))
        anchor = -1  # latest anchor among pivots confirmed on this bar
        for e in sw.events:
            if e.attrs["scale"] != self.scale:
                continue
            p = _Piv(e.event_id, e.anchor_at, e.attrs["anchor_idx"], e.price)
            if e.direction > 0:
                self._hi = p
            else:
                self._lo = p
            anchor = max(anchor, p.anchor_idx)
        if anchor >= 0:  # seed from the bars after the pivot bar (anchor, t]; anchor >= t - n, so the buffer covers it
            leg = [(h, l) for i, h, l in self._recent if i > anchor]
            self._ext_hi, self._ext_lo = max(h for h, _ in leg), min(l for _, l in leg)
        else:
            self._ext_hi = max(self._ext_hi, bar["mid_h"]) if self._ext_hi == self._ext_hi else _NAN
            self._ext_lo = min(self._ext_lo, bar["mid_l"]) if self._ext_lo == self._ext_lo else _NAN

        events: list[Event] = []
        updates: list[StateUpdate] = []
        hi, lo = self._hi, self._lo
        valid = hi is not None and lo is not None and hi.price > lo.price
        if valid:
            key = (hi.event_id, lo.event_id)
            if key != self._key:
                if self._open_id is not None:
                    updates.append(StateUpdate(self._open_id, ts, {"ended_at": ts}))
                eid = f"{self.name}:{self.tf}:{self.scale}:{ts.isoformat()}"
                events.append(Event(
                    event_id=eid, type="dealing_range", direction=0, tf=self.tf, known_at=ts,
                    anchor_at=max(hi.anchor_at, lo.anchor_at), top=hi.price, bottom=lo.price,
                    attrs={"scale": self.scale, "n": self._n,
                           "high_id": hi.event_id, "high_anchor_at": hi.anchor_at.isoformat(), "high_price": hi.price,
                           "low_id": lo.event_id, "low_anchor_at": lo.anchor_at.isoformat(), "low_price": lo.price}))
                self._key, self._open_id, self._change_idx = key, eid, self._idx
        elif self._open_id is not None:  # degenerate pair: the old range no longer describes the market
            updates.append(StateUpdate(self._open_id, ts, {"ended_at": ts}))
            self._key = self._open_id = self._change_idx = None

        feats = self._nan_features()
        if valid:
            width = hi.price - lo.price
            pd = (close - lo.price) / width
            ok = atr is not None and atr > 0
            feats.update(
                dr_pd_pos=pd, dr_pd_pos_clipped=min(1.0, max(0.0, pd)),
                dr_range_atr=width / atr if ok else _NAN,
                dr_dist_eq_atr=(close - (hi.price + lo.price) / 2) / atr if ok else _NAN,
                dr_bars_since_range_change=self._idx - self._change_idx,
                dr_in_range=1.0 if lo.price <= close <= hi.price else 0.0)
            if hi.anchor_idx > lo.anchor_idx:  # last pivot is the high: current leg runs down
                feats.update(dr_leg_dir=-1, dr_retracement_depth=max(0.0, (hi.price - self._ext_lo) / width))
            elif lo.anchor_idx > hi.anchor_idx:
                feats.update(dr_leg_dir=1, dr_retracement_depth=max(0.0, (self._ext_hi - lo.price) / width))
            else:
                feats.update(dr_leg_dir=0)
        self._atr.update(bar["mid_h"], bar["mid_l"], close)  # after all reads
        return Step(events=tuple(events), state_updates=tuple(updates), features=feats)
