import datetime as dt

import polars as pl
import pytest

from smc_ml.data import news

UTC = dt.timezone.utc
HDR = "event,date,time_local,tz,scheduled,source_url\n"
URL = "https://example.gov/x"


def write(tmp_path, rows):
    p = tmp_path / "ev.csv"
    p.write_text(HDR + "".join(r + "\n" for r in rows))
    return p


def test_load_converts_local_times_with_dst(tmp_path):
    p = write(tmp_path, [
        f"NFP,2010-01-08,08:30,America/New_York,true,{URL}",   # EST -> 13:30 UTC
        f"NFP,2010-07-02,08:30,America/New_York,true,{URL}",   # EDT -> 12:30 UTC
        f"ECB,2010-01-14,13:45,Europe/Berlin,true,{URL}",      # CET -> 12:45 UTC
        f"ECB,2010-07-08,13:45,Europe/Berlin,true,{URL}",      # CEST -> 11:45 UTC
    ])
    ev = news.load_events(p)
    got = dict(zip(ev["date"].to_list(), ev["ts"].to_list()))
    assert got["2010-01-08"] == dt.datetime(2010, 1, 8, 13, 30, tzinfo=UTC)
    assert got["2010-07-02"] == dt.datetime(2010, 7, 2, 12, 30, tzinfo=UTC)
    assert got["2010-01-14"] == dt.datetime(2010, 1, 14, 12, 45, tzinfo=UTC)
    assert got["2010-07-08"] == dt.datetime(2010, 7, 8, 11, 45, tzinfo=UTC)
    assert ev["ts"].is_sorted()


@pytest.mark.parametrize("row", [
    f"NFP,2010-01-08,,America/New_York,true,{URL}",        # blank time: never guessed
    f"NFP,2010-01-08,08:30,US/Eastern,true,{URL}",         # unexpected tz
    f"NFP,2010-01-08,08:30,America/New_York,yes,{URL}",    # bad flag
    "NFP,2010-01-08,08:30,America/New_York,true,",         # no source
])
def test_invalid_rows_raise(tmp_path, row):
    with pytest.raises(ValueError):
        news.load_events(write(tmp_path, [row]))


def test_duplicates_raise(tmp_path):
    r = f"CPI,2010-01-15,08:30,America/New_York,true,{URL}"
    with pytest.raises(ValueError, match="duplicate"):
        news.load_events(write(tmp_path, [r, r]))


def test_features_and_unscheduled_never_leak_forward(tmp_path):
    ev = news.load_events(write(tmp_path, [
        f"FOMC,2020-03-03,10:00,America/New_York,false,{URL}",  # emergency cut 15:00 UTC
        f"FOMC,2020-03-18,14:00,America/New_York,true,{URL}",   # 18:00 UTC
    ]))
    ts = pl.Series([
        dt.datetime(2020, 3, 3, 14, 50, tzinfo=UTC),  # 10 min before the surprise
        dt.datetime(2020, 3, 3, 15, 20, tzinfo=UTC),  # 20 min after it
        dt.datetime(2020, 3, 18, 17, 50, tzinfo=UTC),
    ]).cast(pl.Datetime("us", "UTC"))
    f = news.features(ts, ev)
    first = f.row(0, named=True)
    assert first["next_event"] == "FOMC" and first["min_to_next_event"] > 14 * 24 * 60  # points at Mar 18, not the surprise
    assert first["in_blackout"] is False
    assert f["min_since_event"].to_list()[1] == 20 and f["in_blackout"].to_list()[1] is True
    assert f["min_to_next_event"].to_list()[2] == 10 and f["in_blackout"].to_list()[2] is True


def test_features_preserve_input_order(tmp_path):
    ev = news.load_events(write(tmp_path, [f"CPI,2010-01-15,08:30,America/New_York,true,{URL}"]))
    ts = pl.Series([dt.datetime(2010, 1, 16, tzinfo=UTC), dt.datetime(2010, 1, 14, tzinfo=UTC)]).cast(pl.Datetime("us", "UTC"))
    f = news.features(ts, ev)
    assert f["ts"].to_list() == ts.to_list()
    assert f["min_to_next_event"].to_list()[0] is None and f["min_since_event"].to_list()[1] is None
