import datetime as dt

import polars as pl
import pytest

from tcn_alpha.data import news

UTC = dt.timezone.utc
HDR = "event,date,time_local,tz,scheduled,time_source,source_url\n"
URL = "https://example.gov/x"


def write(tmp_path, rows):
    p = tmp_path / "ev.csv"
    p.write_text(HDR + "".join(r + "\n" for r in rows))
    return p


def test_load_converts_local_times_with_dst(tmp_path):
    p = write(tmp_path, [
        f"NFP,2010-01-08,08:30,America/New_York,true,official,{URL}",   # EST -> 13:30 UTC
        f"NFP,2010-07-02,08:30,America/New_York,true,official,{URL}",   # EDT -> 12:30 UTC
        f"ECB,2010-01-14,13:45,Europe/Berlin,true,official,{URL}",      # CET -> 12:45 UTC
        f"ECB,2010-07-08,13:45,Europe/Berlin,true,official,{URL}",      # CEST -> 11:45 UTC
    ])
    ev = news.load_events(p)
    got = dict(zip(ev["date"].to_list(), ev["ts"].to_list()))
    assert got["2010-01-08"] == dt.datetime(2010, 1, 8, 13, 30, tzinfo=UTC)
    assert got["2010-07-02"] == dt.datetime(2010, 7, 2, 12, 30, tzinfo=UTC)
    assert got["2010-01-14"] == dt.datetime(2010, 1, 14, 12, 45, tzinfo=UTC)
    assert got["2010-07-08"] == dt.datetime(2010, 7, 8, 11, 45, tzinfo=UTC)
    assert ev["ts"].is_sorted()


@pytest.mark.parametrize("row", [
    f"NFP,2010-01-08,,America/New_York,true,official,{URL}",        # blank time: never guessed
    f"NFP,2010-01-08,08:30,US/Eastern,true,official,{URL}",         # unexpected tz
    f"NFP,2010-01-08,08:30,America/New_York,yes,official,{URL}",    # bad flag
    "NFP,2010-01-08,08:30,America/New_York,true,official,",         # no source
    f"NFP,2010-01-08,08:30,America/New_York,true,guess,{URL}",      # unknown time_source
])
def test_invalid_rows_raise(tmp_path, row):
    with pytest.raises(ValueError):
        news.load_events(write(tmp_path, [row]))


def test_duplicates_raise(tmp_path):
    r = f"CPI,2010-01-15,08:30,America/New_York,true,official,{URL}"
    with pytest.raises(ValueError, match="duplicate"):
        news.load_events(write(tmp_path, [r, r]))


def test_features_and_unscheduled_never_leak_forward(tmp_path):
    ev = news.load_events(write(tmp_path, [
        f"FOMC,2020-03-03,10:00,America/New_York,false,official,{URL}",  # emergency cut 15:00 UTC
        f"FOMC,2020-03-18,14:00,America/New_York,true,official,{URL}",   # 18:00 UTC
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
    ev = news.load_events(write(tmp_path, [f"CPI,2010-01-15,08:30,America/New_York,true,official,{URL}"]))
    ts = pl.Series([dt.datetime(2010, 1, 16, tzinfo=UTC), dt.datetime(2010, 1, 14, tzinfo=UTC)]).cast(pl.Datetime("us", "UTC"))
    f = news.features(ts, ev)
    assert f["ts"].to_list() == ts.to_list()
    assert f["min_to_next_event"].to_list()[0] is None and f["min_since_event"].to_list()[1] is None


def test_event_response_peaks_at_true_release_time():
    t0 = dt.datetime(2012, 3, 13, 18, 0, tzinfo=UTC)  # 14:00 EDT
    times, mids, m = [], [], 1.3
    for i in range(-720, 720):  # +-1h of S5 candles
        t = t0 + dt.timedelta(seconds=5 * i)
        jump = 15 * 60 <= (t - t0).total_seconds() < 17 * 60  # reaction starts at 14:15
        m += (0.0008 if jump else 0.00001) * (1 if i % 2 else -1)
        times.append(t)
        mids.append(m)
    s5 = pl.DataFrame({"ts": times, "bid_c": mids, "ask_c": mids}).with_columns(pl.col("ts").cast(pl.Datetime("us", "UTC")))
    r = news.event_response(s5, [t0, t0 + dt.timedelta(minutes=15)])
    assert r["ratio"][1] > 10 * r["ratio"][0]


def _reaction_s5(t_react, quiet=0.00001, burst=0.0008):
    t0 = t_react - dt.timedelta(minutes=45)
    times, mids, m = [], [], 1.3
    for i in range(12 * 90):
        t = t0 + dt.timedelta(seconds=5 * i)
        hot = t_react <= t < t_react + dt.timedelta(minutes=2)
        m += (burst if hot else quiet) * (1 if i % 2 else -1)
        times.append(t)
        mids.append(m)
    return pl.DataFrame({"ts": times, "bid_c": mids, "ask_c": mids}).with_columns(pl.col("ts").cast(pl.Datetime("us", "UTC")))


def test_pick_time_chooses_reacting_candidate():
    s5 = _reaction_s5(dt.datetime(2010, 3, 16, 18, 15, tzinfo=UTC))  # 14:15 EDT
    t, ratios = news.pick_time(s5, "2010-03-16", ["14:00", "14:15"])
    assert t == "14:15" and ratios["14:15"] > 5


def test_pick_time_refuses_when_no_reaction():
    s5 = _reaction_s5(dt.datetime(2010, 3, 16, 18, 15, tzinfo=UTC), burst=0.00001)
    t, _ = news.pick_time(s5, "2010-03-16", ["14:00", "14:15"])
    assert t is None


def test_convention_time_source_accepted(tmp_path):
    ev = news.load_events(write(tmp_path, [f"FOMC,2010-03-16,14:15,America/New_York,true,convention,{URL}"]))
    assert ev["time_source"].item() == "convention"
    assert ev["ts"].item() == dt.datetime(2010, 3, 16, 18, 15, tzinfo=UTC)  # EDT
