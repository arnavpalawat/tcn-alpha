import datetime as dt

import polars as pl
import pytest

from tcn_alpha.viz.events import parse_events
from tcn_alpha.viz.sessions import EXAMPLE_D11, Window, intervals

UTC = dt.timezone.utc


def test_kinds_and_end_times(events):
    items = {i.event_id: i for i in parse_events(events)}
    assert items["sw1"].kind == "point"
    assert items["lv1"].kind == "level" and items["lv1"].ended_at is not None
    assert items["fvg1"].kind == "zone" and items["fvg1"].ended_at is None
    assert items["fvg2"].ended_at is not None


def test_known_before_anchor_rejected(events):
    bad = events.with_columns(known_at=pl.col("anchor_at") - pl.duration(minutes=1))
    with pytest.raises(ValueError, match="look-ahead"):
        parse_events(bad)


def test_missing_columns_rejected(events):
    with pytest.raises(ValueError, match="missing"):
        parse_events(events.drop("known_at"))


def test_killzone_dst():
    w = Window("London", "02:00", "05:00")
    def span(d):
        (s, e), = intervals(w, dt.datetime(*d, tzinfo=UTC), dt.datetime(*d, tzinfo=UTC) + dt.timedelta(days=1))
        return s.hour, e.hour
    assert span((2026, 3, 2)) == (7, 10)   # winter: UTC-5
    assert span((2026, 3, 9)) == (6, 9)    # after US DST start


def test_wrapping_window_and_example_table():
    t = dt.datetime(2026, 3, 9, tzinfo=UTC)
    (s, e), *_ = intervals(EXAMPLE_D11[0], t, t + dt.timedelta(days=1))
    assert (e - s) == dt.timedelta(hours=4)
