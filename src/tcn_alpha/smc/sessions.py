"""D11 time and session features (docs/smc-spec.md §1, §4 D11). Deterministic, causal, per bar.

Everything is a function of `bar["ts_close"]` (UTC, converted with zoneinfo; never fixed offsets) and of
bars already seen. Features are stamped at that bar's close (known_at). Prefix: `sess_`.

Conventions chosen where the spec is open
- Windows are evaluated at the instant t = ts_close as half-open [start, end) in NY wall-clock minutes: the
  features describe "now, right after this bar closed", i.e. the state a decision at t would face. So the
  bar closing at 02:00 NY is the first bar inside the London killzone; the bar closing at 00:00 NY is the first
  one outside Asia. Wall-clock minute arithmetic ignores DST shifts inside a day (they occur Sunday 02:00 NY,
  when FX is closed).
- Day of week = weekday of the NY *trading date* (NY wall time + 7h, so 17:00 NY Sunday is already Monday),
  taken at ts_close - 1us so the bar CLOSING exactly at the 17:00 FX-day close keeps its own day (Fri 17:00 -> 4).
- "Midnight open" / "08:30 open" = `mid_o` of the first bar of the current NY calendar day whose `ts_open` is
  >= that instant and within one bar length of it (so gaps never produce a late "open"). Distances (close
  minus open) use mid_c and exist from that bar's close onward; before that, NaN. Coarse TFs: an H1 bar
  opening 09:00 serves as the 08:30 open (30 min late, within one bar length); document-level approximation.
- ATR is ATR[t-1] (Wilder 14, tcn_alpha.smc.indicators); NaN during warmup. pip is a parameter (EURUSD 0.0001).
- DST-gap flag: US (America/New_York) and UK (Europe/London) DST status differ at t (about 2-3 weeks in
  March and 1 week in Oct/Nov).
- London fix window: 15:55-16:05 Europe/London, inclusive. Month-end flag: the London date is the last weekday
  of its month (holidays ignored).
- Rollover `in_rollover`: NY minutes [17:00 - rollover_before, 17:00 + rollover_after] inclusive, defaults 5/10.
- Missing numeric values are NaN (not None) so batch frames infer a float dtype from the first row. Flags are 0/1 ints.
- News: scheduled events feed "min to next"; any event (scheduled or not) feeds "min since". Same semantics
  as tcn_alpha.data.news.features (tests cross-check them); implemented with bisect so per-bar cost is O(log n).
  Blackout tiers (`news_tiers`: event name -> (minutes_before, minutes_after), "*" = default) are placeholders
  until calibrated from S5 spreads; unscheduled events only ever blackout AFTER they happen.
- Event `asian_range` (direction 0): top/bottom = high/low of mid over the 20:00-00:00 NY window, known at the
  bar closing at 00:00 NY (or the first bar after it if that bar is missing). anchor_at = window start.
  Bar edges must hit the window edges: the TF must divide 20:00 and 24:00 counted from the 17:00 NY FX-day open
  (M1..H1, not H2/H4/D). Otherwise ValueError, unless `asian_range=False` (then no asian_range events; every
  other feature is a function of the close instant only and stays valid on any TF).
"""

from __future__ import annotations

import bisect
import datetime as dt
import math
import re
from collections.abc import Mapping
from zoneinfo import ZoneInfo

import polars as pl

from tcn_alpha.smc.core import Bar, Detector, Event, Step
from tcn_alpha.smc.indicators import ATR

NY = ZoneInfo("America/New_York")
LON = ZoneInfo("Europe/London")
UTC = dt.timezone.utc
NAN = math.nan

# name -> (start_min, end_min) in NY wall-clock minutes of day, half-open
KILLZONES: dict[str, tuple[int, int]] = {
    "asia": (20 * 60, 24 * 60),
    "london": (2 * 60, 5 * 60),
    "ny_am": (7 * 60, 10 * 60),
    "london_close": (10 * 60, 12 * 60),
    "ny_pm": (13 * 60 + 30, 16 * 60),
}
_BOUNDARIES = sorted({m % 1440 for s, e in KILLZONES.values() for m in (s, e)})
ROLLOVER_MIN = 17 * 60
DEFAULT_TIER = (15, 30)  # placeholder (minutes before a scheduled event, minutes after any event)


def tf_minutes(tf: str) -> int:
    """Minutes in a TF label: M5, H1, H4, D/D1, W/W1."""
    m = re.fullmatch(r"([MHDW])(\d*)", tf)
    if not m:
        raise ValueError(f"unrecognised timeframe {tf!r}")
    return {"M": 1, "H": 60, "D": 1440, "W": 10080}[m[1]] * int(m[2] or 1)


def check_tf_divides(tf: str, edges_min: list[int], what: str) -> None:
    """ValueError unless every NY minute-of-day edge is a bar boundary of `tf` (bars tile from the 17:00 NY FX-day open)."""
    n = tf_minutes(tf)
    bad = [e for e in edges_min if (e - ROLLOVER_MIN) % n]
    if bad:
        raise ValueError(f"{what}: timeframe {tf} bars do not align with NY minute-of-day edges {sorted(set(bad))}")


def _minute(local: dt.datetime) -> float:
    return local.hour * 60 + local.minute + local.second / 60


def _cyc(minute: float) -> tuple[float, float]:
    a = 2 * math.pi * minute / 1440
    return math.sin(a), math.cos(a)


def _is_last_weekday_of_month(d: dt.date) -> bool:
    if d.weekday() >= 5:
        return False
    for k in range(1, 4):
        n = d + dt.timedelta(days=k)
        if n.month == d.month and n.weekday() < 5:
            return False
    return True


def _ny_instant(d: dt.date, hour: int, minute: int = 0) -> dt.datetime:
    return dt.datetime(d.year, d.month, d.day, hour, minute, tzinfo=NY).astimezone(UTC)


class SessionFeatures(Detector):
    name = "sessions"

    def __init__(self, tf: str, news_events: pl.DataFrame | None = None, *, pip: float = 0.0001, atr_n: int = 14,
                 rollover_before_min: float = 5, rollover_after_min: float = 10,
                 news_tiers: Mapping[str, tuple[float, float]] | None = None, asian_range: bool = True) -> None:
        super().__init__(tf)
        self.asian_range = asian_range
        if asian_range:
            check_tf_divides(tf, [20 * 60, 24 * 60], "SessionFeatures asian_range (pass asian_range=False)")
        self.pip = pip
        self.rb, self.ra = rollover_before_min, rollover_after_min
        self._atr = ATR(atr_n)
        self._day: dt.date | None = None
        self._opens: dict[str, float | None] = {}  # None = not yet; NaN = missed (gap); else price
        self._asia: dict | None = None
        self._news = news_events is not None
        if self._news:
            self.tiers = {"*": DEFAULT_TIER, **(news_tiers or {})}
            ev = news_events.sort("ts")
            self._ts = [t for t in ev["ts"].to_list()]
            self._names = ev["event"].to_list()
            self._sched = ev["scheduled"].to_list()
            self._sched_ts = [t for t, s in zip(self._ts, self._sched) if s]
            self._max_b = max(b for b, _ in self.tiers.values())
            self._max_a = max(a for _, a in self.tiers.values())

    # ------------------------------------------------------------------ pieces
    def _kz(self, m: float) -> tuple[dict[str, int], float, float]:
        flags = {k: int(s <= m < e) for k, (s, e) in KILLZONES.items()}
        since = NAN
        for s, e in KILLZONES.values():
            if s <= m < e:
                since = m - s
        nxt = min(((b - m) % 1440 or 1440) for b in _BOUNDARIES)
        return flags, since, float(nxt)

    def _update_opens(self, bar: Bar, local: dt.datetime) -> None:
        d = local.date()
        if d != self._day:
            self._day = d
            self._opens = {"midnight": None, "0830": None}
        inst = {"midnight": _ny_instant(d, 0), "0830": _ny_instant(d, 8, 30)}
        length = bar["ts_close"] - bar["ts_open"]
        for k, t0 in inst.items():
            if self._opens[k] is None and bar["ts_open"] >= t0:
                self._opens[k] = bar["mid_o"] if bar["ts_open"] - t0 < length else NAN

    def _dist(self, key: str, close: float, atr_prev: float | None) -> tuple[float, float]:
        o = self._opens.get(key)
        if o is None or o != o:
            return NAN, NAN
        diff = close - o
        return (diff / atr_prev if atr_prev else NAN), diff / self.pip

    def _asian(self, bar: Bar, t: dt.datetime, local: dt.datetime, m: float) -> tuple[Event, ...]:
        out: tuple[Event, ...] = ()
        a = self._asia
        if a is not None:
            if t <= a["end"]:
                a["hi"], a["lo"] = max(a["hi"], bar["mid_h"]), min(a["lo"], bar["mid_l"])
            if t >= a["end"]:
                out = (Event(event_id=f"asian_range|{self.tf}|{t.isoformat()}", type="asian_range", direction=0,
                             tf=self.tf, known_at=t, anchor_at=a["start"], top=a["hi"], bottom=a["lo"],
                             attrs={"session_date": a["date"].isoformat()}),)
                self._asia = None
        if self._asia is None and m > 1200:
            d = local.date()
            self._asia = {"start": _ny_instant(d, 20), "end": _ny_instant(d + dt.timedelta(days=1), 0), "date": d,
                          "hi": bar["mid_h"], "lo": bar["mid_l"]}
        return out

    def _news_feats(self, t: dt.datetime) -> dict[str, float]:
        i = bisect.bisect_left(self._sched_ts, t)
        to_next = (self._sched_ts[i] - t).total_seconds() / 60 if i < len(self._sched_ts) else NAN
        j = bisect.bisect_right(self._ts, t)
        since = (t - self._ts[j - 1]).total_seconds() / 60 if j else NAN
        lo = bisect.bisect_left(self._ts, t - dt.timedelta(minutes=self._max_a))
        hi = bisect.bisect_right(self._ts, t + dt.timedelta(minutes=self._max_b))
        blackout = 0
        for k in range(lo, hi):
            before, after = self.tiers.get(self._names[k], self.tiers["*"])
            delta = (t - self._ts[k]).total_seconds() / 60  # >0: event in the past
            if delta >= 0:
                blackout |= delta <= after
            elif self._sched[k]:  # unscheduled events are never known in advance
                blackout |= -delta <= before
        return {"sess_news_min_to_next": to_next, "sess_news_min_since": since, "sess_news_in_blackout": int(blackout)}

    # ------------------------------------------------------------------ step
    def _step(self, bar: Bar) -> Step:
        t = bar["ts_close"]
        local = t.astimezone(NY)
        m = _minute(local)
        atr_prev = self._atr.value  # ATR[t-1]
        if atr_prev is not None and atr_prev <= 0:
            atr_prev = None
        self._update_opens(bar, local)
        kz, since, to_b = self._kz(m)
        uk, ny_s, ny_c = t.astimezone(LON), *_cyc(m)
        u_s, u_c = _cyc(t.hour * 60 + t.minute + t.second / 60)
        london_m = _minute(uk)
        d_mid, p_mid = self._dist("midnight", bar["mid_c"], atr_prev)
        d_830, p_830 = self._dist("0830", bar["mid_c"], atr_prev)
        feats: dict[str, float] = {
            "sess_ny_min_sin": ny_s, "sess_ny_min_cos": ny_c, "sess_utc_min_sin": u_s, "sess_utc_min_cos": u_c,
            "sess_dow": (local.replace(tzinfo=None) - dt.timedelta(microseconds=1) + dt.timedelta(hours=7)).weekday(),
            **{f"sess_kz_{k}": v for k, v in kz.items()},
            "sess_min_since_window_start": since, "sess_min_to_boundary": to_b,
            "sess_dst_gap": int(bool(local.dst()) != bool(uk.dst())),
            "sess_dist_midnight_open_atr": d_mid, "sess_dist_midnight_open_pips": p_mid,
            "sess_dist_0830_open_atr": d_830, "sess_dist_0830_open_pips": p_830,
            "sess_london_fix": int(15 * 60 + 55 <= london_m <= 16 * 60 + 5),
            "sess_month_end": int(_is_last_weekday_of_month(uk.date())),
            "sess_in_rollover": int(ROLLOVER_MIN - self.rb <= m <= ROLLOVER_MIN + self.ra),
        }
        if self._news:
            feats.update(self._news_feats(t))
        events = self._asian(bar, t, local, m) if self.asian_range else ()
        self._atr.update(bar["mid_h"], bar["mid_l"], bar["mid_c"])
        return Step(events=events, features=feats)
