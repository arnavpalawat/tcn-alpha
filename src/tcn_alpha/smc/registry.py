"""D6 liquidity level registry (docs/smc-spec.md §4 D6), incremental, causal, append-only (T5).

Each level is one Event (type "liq_level", direction 0, id `reg:{tf}:{level_type}:{key}`, point `price`,
attrs {level_type, group, side BSL|SSL, ...}, state {swept_at: None, swept_kind: None}) emitted once at the bar
that makes it knowable. The only later change is a StateUpdate {swept_at, swept_kind="breach"}.
Levels: pdh/pdl, pwh/pwl, pmh/pml (mid extremes of the last COMPLETED FX day/week/month; known_at = the
17:00-NY close bar, month = last FX day of the calendar month); asia/london/nyam _high/_low (session close
bar; session = start < ts_close_ny <= end); round (k*50 pips, is_00 = k even, stop zone attrs); placebo (17-pip
grid + offset); swing_high/low (SwingPivots events, or swings="own" = a SwingPivots stepped by the registry itself;
an externally stepped SwingPivots instance is refused: its lockstep with the registry cannot be verified). Grid
levels are emitted lazily once when within `emit_range_pips` of close (side fixed then). If a closing bar is missing
the level is emitted at the next period's first bar (attrs.late). The first period at stream start is not emitted.
Breach (D3): BSL ask_h > L + eps, SSL bid_l < L - eps, eps = max(0.1*ATR[t-1], spread_t + 0.2 pip); a NaN/inf spread
raises ValueError (the spread term must never silently vanish). Normally tested on bars strictly AFTER creation.
Creation-bar test (user decision #3): a level whose creation bar did not itself define it is also tested against
that bar, after emission; if already traded through it gets a StateUpdate at the creation bar and never enters the
unswept books/features. Tested at creation: round, placebo, swing (lazy/late releases: the bar is not the level's
own extreme) and any period/session level emitted late (attrs.late: the emitting bar belongs to the next period).
NOT tested: on-time period/session levels, whose closing bar defines the extreme (it would trivially "breach" it).
Session levels need a TF that divides every session edge counted from the 17:00 NY FX-day open (M1..H1);
otherwise ValueError, unless session_levels=False (then no session levels, running features NaN). Period levels
(pd/pw/pm) work on any TF. Sweep-vs-breakout and EQH/EQL are P1.E2, not here.
Features (distance = level - close on mid; ATR = ATR[t-1]; NaN if unavailable; nearest = unswept):
reg_{g}_{bsl|ssl}_dist_{pips|atr} for g in GROUPS; reg_{bsl|ssl}_dist_{pips|atr} and _age (non-placebo);
reg_n_within_1atr; reg_dist_{00|50}_{pips|atr}; reg_crossed_round_m; reg_bars_since_round_cross;
reg_{asia|london|nyam}_running_{high|low} (NaN outside the session and on its closing bar).
"""

from __future__ import annotations

import bisect
import datetime as dt
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal
from zoneinfo import ZoneInfo

from tcn_alpha.smc.core import Bar, Detector, Event, StateUpdate, Step
from tcn_alpha.smc.indicators import ATR
from tcn_alpha.smc.sessions import check_tf_divides
from tcn_alpha.smc.swings import SwingPivots

NY = ZoneInfo("America/New_York")
_NAN = math.nan
BSL, SSL = "BSL", "SSL"
GROUPS = ("pd", "pw", "pm", "asia", "london", "nyam", "round", "swing", "placebo")
SESSIONS = {"asia": (20 * 60, 24 * 60), "london": (2 * 60, 5 * 60), "nyam": (7 * 60, 10 * 60)}  # minutes NY
_PERIOD_NAMES = {"d": ("pdh", "pdl", "pd"), "w": ("pwh", "pwl", "pw"), "m": ("pmh", "pml", "pm")}
_HI_ID = "\U0010ffff"


def _fx_close_date(loc: dt.datetime) -> dt.date:
    """Calendar date on which the FX day containing the bar interval ending at `loc` closes (17:00 NY)."""
    t = loc - dt.timedelta(microseconds=1)
    return t.date() + dt.timedelta(days=1) if t.time() >= dt.time(17) else t.date()


def _next_fx_close_date(d: dt.date) -> dt.date:
    return d + dt.timedelta(days=3 if d.weekday() == 4 else 1)


class _Book:
    """Unswept levels of one (group, side), sorted by (price, id)."""

    def __init__(self) -> None:
        self.px: list[tuple[float, str]] = []

    def add(self, price: float, eid: str) -> None:
        bisect.insort(self.px, (price, eid))

    def pop_below(self, thr: float) -> list[tuple[float, str]]:  # BSL breach: L < thr
        i = bisect.bisect_left(self.px, (thr, ""))
        out, self.px = self.px[:i], self.px[i:]
        return out

    def pop_above(self, thr: float) -> list[tuple[float, str]]:  # SSL breach: L > thr
        i = bisect.bisect_right(self.px, (thr, _HI_ID))
        out, self.px = self.px[i:], self.px[:i]
        return out

    def remove(self, price: float, eid: str) -> None:
        del self.px[bisect.bisect_left(self.px, (price, eid))]

    def nearest(self, x: float) -> tuple[float, str] | None:
        if not self.px:
            return None
        i = bisect.bisect_left(self.px, (x, ""))
        cands = self.px[max(i - 1, 0):i + 1]
        return min(cands, key=lambda p: abs(p[0] - x))

    def count_within(self, x: float, r: float) -> int:
        return bisect.bisect_right(self.px, (x + r, _HI_ID)) - bisect.bisect_left(self.px, (x - r, ""))


@dataclass
class _Agg:
    key: object = None
    hi: float = -math.inf
    lo: float = math.inf
    hi_ts: dt.datetime | None = None
    lo_ts: dt.datetime | None = None
    partial: bool = False

    def reset(self) -> None:
        self.key, self.hi, self.lo, self.hi_ts, self.lo_ts, self.partial = None, -math.inf, math.inf, None, None, False


@dataclass
class _Meta:
    created_idx: int
    group: str
    side: str
    swept_at: dt.datetime | None = None


@dataclass
class _SwingFeed:
    events: list[Event] = field(default_factory=list)
    ptr: int = 0
    inst_ptr: dict[str, int] = field(default_factory=dict)  # own-SwingPivots read pointer per scale


class LevelRegistry(Detector):
    name = "reg"

    def __init__(self, tf: str, *, pip: float = 0.0001, atr_n: int = 14, spread_col: str = "spread_mean",
                 emit_range_pips: float = 50.0, stop_zone_pips: tuple[float, float] = (5.0, 10.0),
                 placebo_spacing_pips: float = 17.0, placebo_offset_pips: float = 5.0, cross_m: int = 12,
                 swings: Iterable[Event] | Literal["own"] | None = None, n_int: int = 3, n_ext: int = 15,
                 session_levels: bool = True) -> None:
        super().__init__(tf)
        self.pip, self.spread_col, self.emit_range = pip, spread_col, emit_range_pips * pip
        self.stop_zone = stop_zone_pips
        self.grid = 50 * pip
        self.p_spacing, self.p_offset = placebo_spacing_pips * pip, placebo_offset_pips * pip
        self.cross_m = cross_m
        self._atr = ATR(atr_n)
        self._idx = -1
        self._books = {(g, s): _Book() for g in GROUPS for s in (BSL, SSL)}
        self._meta: dict[str, _Meta] = {}
        self._events: dict[str, Event] = {}
        self._grid_done: set[tuple[str, int]] = set()
        self._aggs = {k: _Agg() for k in ("d", "w", "m", *SESSIONS)}
        self._prev_close: float | None = None
        self._last_cross: int | None = None
        self._swing = _SwingFeed()
        self._swing_src: SwingPivots | None = None
        self._swing_seen: set[str] = set()
        self._fresh: list[str] = []  # ids created this bar that must also be tested against this bar (see docstring)
        self.session_levels = session_levels
        if session_levels:
            check_tf_divides(tf, [e for ab in SESSIONS.values() for e in ab], "LevelRegistry session levels (pass session_levels=False)")
        self._own_swings = isinstance(swings, str)
        if self._own_swings:
            # swings="own": the registry builds and steps its own SwingPivots (same bar, BEFORE _emit_swings), so a swing
            # level is released on exactly the pivot's confirmation bar with no external lockstep to get wrong.
            if swings != "own":
                raise ValueError(f"swings must be events, a SwingPivots, 'own' or None, got {swings!r}")
            self._swing_src = SwingPivots(tf, n_int=n_int, n_ext=n_ext, atr_n=atr_n)
        elif isinstance(swings, SwingPivots):
            raise TypeError('an externally stepped SwingPivots instance is not supported (breaches/releases would lag a bar); '
                            'pass swings="own" or its events')
        elif swings is not None:
            self._swing.events = sorted((e for e in swings if e.type in ("swing_high", "swing_low")), key=lambda e: e.known_at)

    # ------------------------------------------------------------------ public views
    def levels(self) -> list[dict]:
        """Current view of every level emitted so far (events are immutable; swept_at is folded state)."""
        return [{"event": self._events[eid], "swept_at": m.swept_at, "swept_kind": "breach" if m.swept_at else None,
                 "age": self._idx - m.created_idx} for eid, m in self._meta.items()]

    # ------------------------------------------------------------------ creation
    def _add(self, out: list[Event], level_type: str, group: str, side: str, price: float, key: str,
             anchor_at: dt.datetime, ts: dt.datetime, attrs: dict, check: bool = True) -> None:
        eid = f"{self.name}:{self.tf}:{level_type}:{key}"
        if eid in self._events:
            return
        ev = Event(event_id=eid, type="liq_level", direction=0, tf=self.tf, known_at=ts, anchor_at=anchor_at,
                   price=price, attrs={"level_type": level_type, "group": group, "side": side, **attrs},
                   state={"swept_at": None, "swept_kind": None})
        self._events[eid] = ev
        self._meta[eid] = _Meta(self._idx, group, side)
        self._books[(group, side)].add(price, eid)
        out.append(ev)
        if check:
            self._fresh.append(eid)

    def _advance(self, name: str, key: object, bar: Bar, ts: dt.datetime, is_end: bool) -> list[tuple]:
        """Fold this bar into aggregate `name`; return finished periods as (key, hi, hi_ts, lo, lo_ts, late, partial)."""
        agg, done = self._aggs[name], []
        if agg.key is not None and agg.key != key:  # period ended without its closing bar: emit late
            done.append((agg.key, agg.hi, agg.hi_ts, agg.lo, agg.lo_ts, True, agg.partial))
            agg.reset()
        if key is None:
            return done
        if agg.key is None:
            agg.key, agg.partial = key, self._idx == 0
        if bar["mid_h"] > agg.hi:
            agg.hi, agg.hi_ts = bar["mid_h"], ts
        if bar["mid_l"] < agg.lo:
            agg.lo, agg.lo_ts = bar["mid_l"], ts
        if is_end:
            done.append((agg.key, agg.hi, agg.hi_ts, agg.lo, agg.lo_ts, False, agg.partial))
            agg.reset()
        return done

    def _emit_pair(self, out, names, key_s, fin, ts, extra) -> None:
        key, hi, hi_ts, lo, lo_ts, late, partial = fin
        if partial:
            return
        hn, ln, grp = names
        self._add(out, hn, grp, BSL, hi, f"{key_s}", hi_ts, ts, {"late": late, "period": key_s, **extra}, check=late)
        self._add(out, ln, grp, SSL, lo, f"{key_s}", lo_ts, ts, {"late": late, "period": key_s, **extra}, check=late)

    def _periods(self, out: list[Event], ts: dt.datetime, bar: Bar) -> dict:
        loc = ts.astimezone(NY)
        cd = _fx_close_date(loc)
        day_end = loc.time() == dt.time(17)
        week_end = day_end and cd.weekday() == 4
        month_end = day_end and _next_fx_close_date(cd).month != cd.month
        iso = cd.isocalendar()
        specs = {"d": (cd.isoformat(), day_end), "w": (f"{iso[0]}-W{iso[1]:02d}", week_end),
                 "m": (f"{cd.year}-{cd.month:02d}", month_end)}
        for k, (key, end) in specs.items():
            for fin in self._advance(k, key, bar, ts, end):
                n = _PERIOD_NAMES[k]
                self._emit_pair(out, (n[0], n[1], n[2]), fin[0], fin, ts, {})
        if not self.session_levels:
            return {f"reg_{s}_running_{hl}": _NAN for s in SESSIONS for hl in ("high", "low")}
        midnight = loc.time() == dt.time(0)
        m = 24 * 60 if midnight else loc.hour * 60 + loc.minute + (loc.second > 0)
        sdate = loc.date() - dt.timedelta(days=1) if midnight else loc.date()
        running: dict[str, float] = {}
        for s, (a, b) in SESSIONS.items():
            inside = a < m <= b
            key = f"{sdate.isoformat()}" if inside else None
            agg_before = self._aggs[s]
            for fin in self._advance(s, key, bar, ts, inside and m == b):
                self._emit_pair(out, (f"{s}_high", f"{s}_low", s), fin[0], fin, ts, {})
            if inside and agg_before.key is not None:
                running[f"reg_{s}_running_high"], running[f"reg_{s}_running_low"] = agg_before.hi, agg_before.lo
            else:
                running[f"reg_{s}_running_high"] = running[f"reg_{s}_running_low"] = _NAN
        return running

    def _emit_grids(self, out: list[Event], ts: dt.datetime, close: float) -> None:
        r = self.emit_range
        lo, hi = close - r, close + r
        for kind, spacing, offset in (("round", self.grid, 0.0), ("placebo", self.p_spacing, self.p_offset)):
            for k in range(math.floor((lo - offset) / spacing), math.ceil((hi - offset) / spacing) + 1):
                price = round(offset + k * spacing, 10)
                if abs(price - close) > r or (kind, k) in self._grid_done:
                    continue
                self._grid_done.add((kind, k))
                side = BSL if price >= close else SSL
                sgn = 1 if side == BSL else -1
                attrs = {"k": k, "stop_zone_near": round(price + sgn * self.stop_zone[0] * self.pip, 10),
                         "stop_zone_far": round(price + sgn * self.stop_zone[1] * self.pip, 10)}
                if kind == "round":
                    attrs["is_00"] = k % 2 == 0
                else:
                    attrs["placebo"] = True
                self._add(out, kind, kind, side, price, str(k), ts, ts, attrs)

    def _emit_swings(self, out: list[Event], ts: dt.datetime) -> None:
        pend: list[tuple[str, int, float, dt.datetime, dict]] = []  # (src_id, direction, price, anchor, attrs)
        f = self._swing
        while f.ptr < len(f.events) and f.events[f.ptr].known_at <= ts:
            e = f.events[f.ptr]
            f.ptr += 1
            pend.append((e.event_id, e.direction, e.price, e.anchor_at, {"scale": e.attrs.get("scale")}))
        if self._swing_src is not None:  # own SwingPivots, stepped just before this call
            for sc in self._swing_src.scales:  # a pivot is knowable at its anchor idx + n, by OUR bar counter
                p = f.inst_ptr.get(sc.name, 0)
                while p < len(sc.pivots) and sc.pivots[p].anchor_idx + sc.n <= self._idx:
                    pv = sc.pivots[p]
                    pend.append((pv.event_id, pv.kind, pv.price, pv.anchor_at, {"scale": sc.name}))
                    p += 1
                f.inst_ptr[sc.name] = p
        for src, d, price, anchor, a in pend:
            if src in self._swing_seen:
                continue
            self._swing_seen.add(src)
            lt = "swing_high" if d > 0 else "swing_low"
            self._add(out, lt, "swing", BSL if d > 0 else SSL, price, f"{a['scale']}:{anchor.isoformat()}", anchor, ts,
                      {**a, "source_id": src})

    # ------------------------------------------------------------------ step
    def _step(self, bar: Bar) -> Step:
        spread = bar[self.spread_col]
        if not math.isfinite(spread):
            raise ValueError(f"reg: non-finite {self.spread_col} at {bar['ts_close']}; eps would silently drop its spread term")
        self._idx += 1
        ts, close = bar["ts_close"], bar["mid_c"]
        atr = self._atr.value  # ATR[t-1]: read BEFORE this bar is fed
        atr_ok = atr is not None and atr > 0
        events: list[Event] = []
        updates: list[StateUpdate] = []

        # 1. breaches, against levels created on EARLIER bars only
        eps = max(0.1 * atr if atr_ok else 0.0, spread + 0.2 * self.pip)
        hit: list[str] = []
        for (g, side), book in self._books.items():
            popped = book.pop_below(bar["ask_h"] - eps) if side == BSL else book.pop_above(bar["bid_l"] + eps)
            hit += [eid for _, eid in popped]
        for eid in sorted(hit):
            self._meta[eid].swept_at = ts
            updates.append(StateUpdate(eid, ts, {"swept_at": ts, "swept_kind": "breach"}))

        # 2. new levels (known at this bar's close)
        if self._own_swings:
            self._swing_src.update(bar)
        running = self._periods(events, ts, bar)
        self._emit_grids(events, ts, close)
        self._emit_swings(events, ts)
        for eid in sorted(self._fresh):  # creation-bar test: already traded through when it became knowable
            m, px = self._meta[eid], self._events[eid].price
            if px < bar["ask_h"] - eps if m.side == BSL else px > bar["bid_l"] + eps:
                self._books[(m.group, m.side)].remove(px, eid)
                m.swept_at = ts
                updates.append(StateUpdate(eid, ts, {"swept_at": ts, "swept_kind": "breach"}))
        self._fresh.clear()

        # 3. features
        f = self._features(close, atr if atr_ok else None)
        f.update(running)
        self._atr.update(bar["mid_h"], bar["mid_l"], close)  # after all reads
        return Step(events=tuple(events), state_updates=tuple(updates), features=f)

    def _features(self, close: float, atr: float | None) -> dict:
        f: dict = {}
        best: dict[str, tuple[float, str] | None] = {BSL: None, SSL: None}
        n_in = 0
        for g in GROUPS:
            for side in (BSL, SSL):
                book = self._books[(g, side)]
                n = book.nearest(close)
                d = n[0] - close if n else _NAN
                s = side.lower()
                f[f"reg_{g}_{s}_dist_pips"] = d / self.pip
                f[f"reg_{g}_{s}_dist_atr"] = d / atr if n and atr else _NAN
                if g == "placebo":
                    continue
                if atr:
                    n_in += book.count_within(close, atr)
                if n and (best[side] is None or abs(n[0] - close) < abs(best[side][0] - close)):
                    best[side] = n
        for side in (BSL, SSL):
            n, s = best[side], side.lower()
            d = n[0] - close if n else _NAN
            f[f"reg_{s}_dist_pips"] = d / self.pip
            f[f"reg_{s}_dist_atr"] = d / atr if n and atr else _NAN
            f[f"reg_{s}_age"] = self._idx - self._meta[n[1]].created_idx if n else _NAN
        f["reg_n_within_1atr"] = n_in if atr else _NAN
        kk = close / self.grid
        for name, par in (("00", 0), ("50", 1)):
            k = 2 * round((kk - par) / 2) + par
            d = k * self.grid - close
            f[f"reg_dist_{name}_pips"] = d / self.pip
            f[f"reg_dist_{name}_atr"] = d / atr if atr else _NAN
        line = math.floor(kk + 1e-9)
        if self._prev_close is not None and math.floor(self._prev_close / self.grid + 1e-9) != line:
            self._last_cross = self._idx
        self._prev_close = close
        since = self._idx - self._last_cross if self._last_cross is not None else None
        f["reg_crossed_round_m"] = int(since is not None and since < self.cross_m)
        f["reg_bars_since_round_cross"] = since if since is not None else _NAN
        return f
