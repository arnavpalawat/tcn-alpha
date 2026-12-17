"""Higher-timeframe structure alignment (docs/smc-spec.md §1 HTF join, §4 D2/D3/D5, §6 T2). Mid geometry.

`HTFAlignment(tf, htfs=("H1","H4"))` is fed the ENTRY-TF bar stream (e.g. M5) and aggregates HTF bars from it.

Completion rule (the whole causality story)
- Bucket bounds come from `tcn_alpha.data.bars.bucket` (one-row frame, UTC/NY/DST math is never re-implemented),
  evaluated at the LTF bar's `ts_open` (a bar belongs to the bucket containing its open) and cached per bucket.
- An HTF bar completes at the LTF bar whose ts_close == the bucket ts_close ("on time"). If that LTF bar is
  missing (gap), it completes at the first LTF bar of a LATER bucket ("late", attrs late=True); that bar is NOT
  part of the completed HTF bar. Never earlier. Nothing about the forming bar reaches any feature or event.
- Each HTF has its own `MarketStructure` fed completed HTF bars only (lockstep, structure.py is not re-implemented).
  Aggregate quirks: spread_mean is the mean of the LTF bar means (not S5-weighted); structure ignores spreads.

Events: HTF structure events are re-emitted with type "bos"/"choch" kept, tf=<HTF>, event_id `htf:` + the
structure id (`htf:structure:H1:int:bos:<HTF ts_close>`), known_at = the LTF bar close that completed the HTF
bar (>= HTF ts_close, so anchor_at <= known_at holds). attrs gain htf_open, htf_close, late, ltf_tf. StateUpdates
are re-stamped the same way. LTF structure events are used internally for alignment and NOT re-emitted.

Features per HTF h and scale s in {int, ext}, prefix `htf_{h}_{s}_`, as of the last COMPLETED HTF bar:
  state              +1/-1/0 (0 until a first HTF break)
  bars_since_change  LTF rows since the completion bar at which `state` last changed (NaN if never)
  dist_protected_atr HTF structure's signed distance to its protected level in HTF ATR, AS OF THE HTF CLOSE
                     (stale between HTF closes by design; NaN if no protected level / ATR warmup)
Per HTF h (prefix `htf_{h}_`):
  bars_since_close   LTF rows since the last HTF completion (NaN before the first)
  aligned_last_ltf_break  last LTF break (bos/choch of `ltf_scale`, direction carried) vs the current HTF
                     state of `htf_scale`: +1 same sign, -1 opposite, 0 if no LTF break yet or HTF state is 0
  ltf_state_agree    LTF structure state (`ltf_scale`) vs HTF state (`htf_scale`): +1 same, -1 opposite, 0 if either is 0
Defaults htf_scale = ltf_scale = "int" (ext n=15 on H4 needs >2.5 days to confirm anything).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
from dataclasses import dataclass, field
from typing import Any

import polars as pl

from tcn_alpha.data import bars as bars_mod
from tcn_alpha.smc.core import Bar, Detector, Event, StateUpdate, Step
from tcn_alpha.smc.structure import MarketStructure

_NAN = math.nan
_SIDES = ("mid", "bid", "ask")
_UTC_US = pl.Datetime("us", "UTC")


def htf_bounds(tf: str, ts: dt.datetime) -> tuple[dt.datetime, dt.datetime]:
    """(ts_open, ts_close) of the `tf` bucket containing `ts`, via the bars layer's own `bucket` rule."""
    row = bars_mod.bucket(pl.DataFrame({"ts": [ts]}, schema={"ts": _UTC_US}), tf).row(0, named=True)
    return row["ts_open"], row["ts_close"]


@dataclass
class _Acc:
    open: dt.datetime
    close: dt.datetime
    bars: list[Bar] = field(default_factory=list)

    def build(self) -> dict[str, Any]:
        b = self.bars
        out: dict[str, Any] = {"ts_open": self.open, "ts_close": self.close}
        for s in _SIDES:
            out |= {f"{s}_o": b[0][f"{s}_o"], f"{s}_h": max(x[f"{s}_h"] for x in b),
                    f"{s}_l": min(x[f"{s}_l"] for x in b), f"{s}_c": b[-1][f"{s}_c"]}
        out |= {"spread_o": b[0]["spread_o"], "spread_c": b[-1]["spread_c"],
                "spread_mean": sum(x["spread_mean"] for x in b) / len(b), "spread_max": max(x["spread_max"] for x in b),
                "volume": sum(x["volume"] for x in b), "n_s5": sum(x["n_s5"] for x in b),
                "has_flagged": any(x["has_flagged"] for x in b)}
        return out


@dataclass
class _HTF:
    name: str
    ms: MarketStructure
    cur: _Acc | None = None
    completed: list[dict[str, Any]] = field(default_factory=list)  # built bars + completed_at + late (inspection/tests)
    last_complete_idx: int | None = None
    prev_state: dict[str, int] = field(default_factory=lambda: {"int": 0, "ext": 0})
    change_idx: dict[str, int | None] = field(default_factory=lambda: {"int": None, "ext": None})
    dist: dict[str, float] = field(default_factory=lambda: {"int": _NAN, "ext": _NAN})


class HTFAlignment(Detector):
    name = "htf"

    def __init__(self, tf: str, htfs: tuple[str, ...] = ("H1", "H4"), *, n_int: int = 3, n_ext: int = 15,
                 atr_n: int = 14, htf_scale: str = "int", ltf_scale: str = "int") -> None:
        super().__init__(tf)
        bad = [h for h in htfs if h not in ("H1", "H4", "D", "W")]
        if bad or not htfs or len(set(htfs)) != len(htfs):
            raise ValueError(f"htfs must be unique members of H1/H4/D/W, got {htfs}")
        if htf_scale not in ("int", "ext") or ltf_scale not in ("int", "ext"):
            raise ValueError("scales must be 'int' or 'ext'")
        self.htf_scale, self.ltf_scale = htf_scale, ltf_scale
        kw = dict(n_int=n_int, n_ext=n_ext, atr_n=atr_n)
        self._htf = {h: _HTF(h, MarketStructure(h, **kw)) for h in htfs}
        self._ltf = MarketStructure(tf, **kw)
        self._last_break = 0  # direction of the last LTF break on ltf_scale
        self._idx = -1

    def completed(self, h: str) -> list[dict[str, Any]]:
        """Completed HTF bars so far (bar dict + `completed_at` LTF close + `late`)."""
        return self._htf[h].completed

    def _complete(self, st: _HTF, now: dt.datetime, late: bool, events: list[Event], ups: list[StateUpdate]) -> None:
        acc = st.cur
        st.cur = None
        hbar = acc.build()
        st.completed.append({**hbar, "completed_at": now, "late": late})
        st.last_complete_idx = self._idx
        step = st.ms.update(hbar)
        extra = {"htf_open": acc.open.isoformat(), "htf_close": acc.close.isoformat(), "late": late, "ltf_tf": self.tf}
        for e in step.events:
            events.append(dataclasses.replace(e, event_id=f"htf:{e.event_id}", known_at=now, attrs={**e.attrs, **extra}))
        for u in step.state_updates:
            ups.append(dataclasses.replace(u, event_id=f"htf:{u.event_id}", known_at=now))
        for s, sc in st.ms.scales.items():
            if sc.state != st.prev_state[s]:
                st.change_idx[s] = self._idx
                st.prev_state[s] = sc.state
            st.dist[s] = step.features[f"struct_{s}_dist_protected_atr"]

    def _step(self, bar: Bar) -> Step:
        self._idx += 1
        ts, opn = bar["ts_close"], bar["ts_open"]
        lstep = self._ltf.update(bar)
        for e in lstep.events:
            if e.attrs["scale"] == self.ltf_scale:
                self._last_break = e.direction
        events: list[Event] = []
        ups: list[StateUpdate] = []
        feats: dict[str, Any] = {}
        for h, st in self._htf.items():
            if st.cur is not None and opn >= st.cur.close:  # closing LTF bar was missing: complete late, bar excluded
                self._complete(st, ts, True, events, ups)
            if st.cur is None:
                st.cur = _Acc(*htf_bounds(h, opn))
            st.cur.bars.append(bar)
            if ts == st.cur.close:
                self._complete(st, ts, False, events, ups)
            feats |= self._features(st)
        return Step(events=tuple(events), state_updates=tuple(ups), features=feats)

    def _features(self, st: _HTF) -> dict[str, Any]:
        p = f"htf_{st.name}_"
        f: dict[str, Any] = {}
        for s, sc in st.ms.scales.items():
            ci = st.change_idx[s]
            f[f"{p}{s}_state"] = sc.state
            f[f"{p}{s}_bars_since_change"] = self._idx - ci if ci is not None else _NAN
            f[f"{p}{s}_dist_protected_atr"] = st.dist[s]
        hs, ls = st.ms.scales[self.htf_scale].state, self._ltf.scales[self.ltf_scale].state
        f[p + "bars_since_close"] = self._idx - st.last_complete_idx if st.last_complete_idx is not None else _NAN
        f[p + "aligned_last_ltf_break"] = 0 if hs == 0 or self._last_break == 0 else (1 if hs == self._last_break else -1)
        f[p + "ltf_state_agree"] = 0 if hs == 0 or ls == 0 else (1 if hs == ls else -1)
        return f
