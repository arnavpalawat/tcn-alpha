"""Session / killzone shading windows. The window table is user decision D7 (open): callers pass it in."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from zoneinfo import ZoneInfo

UTC = dt.timezone.utc


@dataclass(frozen=True)
class Window:
    """Wall-clock window in `tz` ("HH:MM"). end <= start wraps past midnight (e.g. 20:00-00:00)."""

    name: str
    start: str
    end: str
    tz: str = "America/New_York"
    color: str = "rgba(120,120,120,0.08)"


# Example only: spec §4 D11 proposals, NOT a frozen table (PENDING D7). Not used by default.
EXAMPLE_D11 = (
    Window("Asia KZ", "20:00", "00:00", color="rgba(120,120,200,0.10)"),
    Window("London KZ", "02:00", "05:00", color="rgba(200,160,60,0.12)"),
    Window("NY AM KZ", "07:00", "10:00", color="rgba(60,160,120,0.12)"),
    Window("NY PM KZ", "13:30", "16:00", color="rgba(200,100,100,0.10)"),
)


def _t(s: str) -> dt.time:
    return dt.time.fromisoformat(s)


def intervals(w: Window, start: dt.datetime, end: dt.datetime) -> list[tuple[dt.datetime, dt.datetime]]:
    """UTC intervals of window `w` overlapping [start, end]; DST handled by the tz database."""
    tz = ZoneInfo(w.tz)
    day = start.astimezone(tz).date() - dt.timedelta(days=1)
    last = end.astimezone(tz).date() + dt.timedelta(days=1)
    out = []
    while day <= last:
        s = dt.datetime.combine(day, _t(w.start), tz)
        e_day = day if _t(w.end) > _t(w.start) else day + dt.timedelta(days=1)
        e = dt.datetime.combine(e_day, _t(w.end), tz)
        s_utc, e_utc = s.astimezone(UTC), e.astimezone(UTC)
        if e_utc > start and s_utc < end:
            out.append((max(s_utc, start), min(e_utc, end)))
        day += dt.timedelta(days=1)
    return out
