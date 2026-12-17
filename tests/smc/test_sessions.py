import datetime as dt
import math
import random
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from tcn_alpha.data import news
from tcn_alpha.smc.core import run_detector
from tcn_alpha.smc.sessions import SessionFeatures
from tcn_alpha.smc.testing import assert_detector_contract, make_bars, random_bars

UTC = dt.timezone.utc
FLAT = (1.1000, 1.1005, 1.0995, 1.1000)  # TR 0.0010
TS = pl.Datetime("us", "UTC")


def day(start: dt.datetime, n: int = 288, minutes: int = 5, **kw):
    """Flat bars from `start` (first ts_close), run through SessionFeatures; returns the features frame."""
    bars = make_bars([FLAT] * n, start=start, minutes=minutes)
    return run_detector(SessionFeatures("M5", **kw), bars).features


def first(f: pl.DataFrame, col: str):
    return f.filter(pl.col(col) == 1)["ts_close"][0]


def utc(*a):
    return dt.datetime(*a, tzinfo=UTC)


def events_frame(rows):
    return pl.DataFrame({"ts": [r[0] for r in rows], "event": [r[1] for r in rows], "scheduled": [r[2] for r in rows]},
                        schema={"ts": TS, "event": pl.String, "scheduled": pl.Boolean})


def test_contract_t1_t4_t5():
    assert_detector_contract(lambda: SessionFeatures("M5"))
    ev = events_frame([(utc(2024, 1, 2, 3, 0), "NFP", True), (utc(2024, 1, 2, 9, 0), "EMERG", False)])
    assert_detector_contract(lambda: SessionFeatures("M5", news_events=ev), random_bars(seed=3))


# ----------------------------------------------------------------------------- T3 DST
@pytest.mark.parametrize("d, rollover_start, rollover_end, open_0830", [
    ((2024, 7, 9), utc(2024, 7, 9, 20, 55), utc(2024, 7, 9, 21, 10), utc(2024, 7, 9, 12, 35)),   # US summer
    ((2024, 1, 9), utc(2024, 1, 9, 21, 55), utc(2024, 1, 9, 22, 10), utc(2024, 1, 9, 13, 35)),   # US winter
])
def test_rollover_and_830_open_follow_ny_clock(d, rollover_start, rollover_end, open_0830):
    f = day(utc(*d, 0, 5))
    roll = f.filter(pl.col("sess_in_rollover") == 1)["ts_close"]
    assert (roll[0], roll[-1], roll.len()) == (rollover_start, rollover_end, 4)  # 16:55, 17:00, 17:05, 17:10 NY
    # the 08:30 NY open bar is the one opening at 12:30 / 13:30 UTC, available from its close
    assert f.filter(pl.col("sess_dist_0830_open_pips").is_not_nan())["ts_close"][0] == open_0830


@pytest.mark.parametrize("d, london_start, nyam_start, nypm_start, asia_start", [
    ((2024, 7, 9), utc(2024, 7, 9, 6, 0), utc(2024, 7, 9, 11, 0), utc(2024, 7, 9, 17, 30), utc(2024, 7, 9, 0, 0)),
    ((2024, 1, 9), utc(2024, 1, 9, 7, 0), utc(2024, 1, 9, 12, 0), utc(2024, 1, 9, 18, 30), utc(2024, 1, 9, 1, 0)),
])
def test_killzone_boundaries_shift_with_dst(d, london_start, nyam_start, nypm_start, asia_start):
    f = day(utc(*d, 0, 5))
    assert first(f, "sess_kz_london") == london_start
    assert first(f, "sess_kz_ny_am") == nyam_start
    assert first(f, "sess_kz_ny_pm") == nypm_start
    # Asia opens 20:00 NY: 00:00 UTC (summer, previous NY evening) / 01:00 UTC (winter); first bar at/after
    asia = f.filter(pl.col("sess_kz_asia") == 1)["ts_close"]
    assert asia[0] == asia_start or asia[0] == asia_start + dt.timedelta(minutes=5)
    assert f.filter(pl.col("sess_kz_london") == 1).height == 36  # 3h of M5 bars, half-open [02:00, 05:00)


@pytest.mark.parametrize("when, flag", [
    (utc(2021, 3, 16, 12), 1),   # US moved Mar 14, UK not until Mar 28
    (utc(2021, 3, 30, 12), 0),   # both on summer time
    (utc(2021, 7, 1, 12), 0),
    (utc(2021, 1, 5, 12), 0),
    (utc(2021, 11, 3, 12), 1),   # UK left DST Oct 31, US Nov 7
    (utc(2021, 11, 9, 12), 0),
])
def test_dst_gap_week_flag(when, flag):
    f = run_detector(SessionFeatures("M5"), make_bars([FLAT], start=when)).features
    assert f["sess_dst_gap"][0] == flag


# ----------------------------------------------------------------------------- hand-checked
def test_hand_checked_bar_with_open_distance():
    bars = make_bars([FLAT] * 14 + [(1.1000, 1.1012, 1.0998, 1.1010)], start=utc(2024, 7, 9, 11, 25))
    f = run_detector(SessionFeatures("M5"), bars).features.row(14, named=True)  # closes 12:35 UTC = 08:35 NY, Tuesday
    assert f["sess_ny_min_sin"] == pytest.approx(math.sin(2 * math.pi * 515 / 1440))
    assert f["sess_utc_min_cos"] == pytest.approx(math.cos(2 * math.pi * 755 / 1440))
    assert f["sess_dow"] == 1
    assert (f["sess_kz_ny_am"], f["sess_kz_asia"], f["sess_kz_london"]) == (1, 0, 0)
    assert f["sess_min_since_window_start"] == 95 and f["sess_min_to_boundary"] == 85
    assert f["sess_dist_0830_open_pips"] == pytest.approx(10.0)
    assert f["sess_dist_0830_open_atr"] == pytest.approx(1.0)  # ATR[t-1] = 0.0010
    assert math.isnan(f["sess_dist_midnight_open_pips"])  # no bar at/after midnight NY in this series
    assert (f["sess_dst_gap"], f["sess_in_rollover"], f["sess_london_fix"], f["sess_month_end"]) == (0, 0, 0, 0)


def test_trading_day_dow_rolls_at_1700_ny_and_open_not_available_early():
    f = day(utc(2024, 7, 7, 20, 55), n=4)  # Sun 16:55 NY .. 17:10 NY
    # the bar closing exactly at 17:00 NY keeps its own (Sunday) day; Monday's FX day starts with the 17:05 close
    assert f["sess_dow"].to_list() == [6, 6, 0, 0]
    g = day(utc(2024, 7, 9, 1, 0), n=3)  # 21:00 NY: opens of the new calendar day have not happened
    assert g["sess_dist_midnight_open_pips"].is_nan().all()


def test_midnight_open_distance_and_gap_guard():
    bars = make_bars([(1.1000, 1.1004, 1.0996, 1.1002)] * 3 + [(1.1050, 1.1060, 1.1040, 1.1070)], start=utc(2024, 7, 9, 4, 5))
    f = run_detector(SessionFeatures("M5"), bars).features
    assert f["sess_dist_midnight_open_pips"][0] == pytest.approx(2.0)  # first bar opens 04:00 UTC = 00:00 NY
    assert f["sess_dist_midnight_open_pips"][3] == pytest.approx(70.0)
    late = make_bars([FLAT] * 2, start=utc(2024, 7, 9, 5, 0))  # first bar opens 04:55: >= 1 bar after the instant
    g = run_detector(SessionFeatures("M5"), late).features
    assert g["sess_dist_midnight_open_pips"].is_nan().all()


def test_london_fix_month_end_and_rollover_params():
    f = day(utc(2024, 5, 31, 14, 40), n=9)  # Fri 31 May 2024 (last weekday), BST: fix 15:55-16:05 London = 14:55-15:05 UTC
    flags = dict(zip(f["ts_close"].dt.strftime("%H:%M"), f["sess_london_fix"]))
    assert [k for k, v in flags.items() if v] == ["14:55", "15:00", "15:05"]
    assert f["sess_month_end"].to_list() == [1] * 9
    assert day(utc(2024, 5, 30, 12, 0), n=1)["sess_month_end"][0] == 0
    h = day(utc(2024, 7, 9, 20, 40), n=36, rollover_before_min=0, rollover_after_min=0)
    assert h["sess_in_rollover"].sum() == 1 and first(h, "sess_in_rollover") == utc(2024, 7, 9, 21, 0)


def test_asian_range_event():
    bars = make_bars([(1.1, 1.1010 + 0.0001 * i, 1.0990 - 0.00005 * i, 1.1) for i in range(60)], start=utc(2024, 1, 9, 0, 55))
    r = run_detector(SessionFeatures("M5"), bars)  # 19:55 NY .. 00:50 NY
    (e,) = r.events.iter_rows(named=True)
    assert e["type"] == "asian_range" and e["known_at"] == utc(2024, 1, 9, 5, 0)  # bar closing 00:00 NY
    assert e["anchor_at"] == utc(2024, 1, 9, 1, 0)
    # i=0 closes 19:55 NY (before the window, excluded); i=1..60 are inside, bars after 00:00 are excluded
    hi = max(1.1010 + 0.0001 * i for i in range(1, 60) if bars["ts_close"][i] <= e["known_at"])
    lo = min(1.0990 - 0.00005 * i for i in range(1, 60) if bars["ts_close"][i] <= e["known_at"])
    assert e["top"] == pytest.approx(hi) and e["bottom"] == pytest.approx(lo)


# ----------------------------------------------------------------------------- news
EV = events_frame([
    (utc(2024, 7, 9, 12, 30), "NFP", True),
    (utc(2024, 7, 9, 15, 0), "EMERGENCY", False),
])


def news_frame(**kw):
    bars = make_bars([FLAT] * 61, start=utc(2024, 7, 9, 11, 0))  # 11:00 .. 16:00
    return run_detector(SessionFeatures("M5", news_events=EV, **kw), bars).features.with_columns(
        pl.col("ts_close").dt.strftime("%H:%M").alias("hm")).select("hm", pl.col("^sess_news.*$"))


def row(f, hm):
    return f.filter(pl.col("hm") == hm).row(0, named=True)


def test_news_blackout_and_no_lookahead_to_unscheduled():
    f = news_frame()
    assert row(f, "12:00")["sess_news_min_to_next"] == 30 and row(f, "12:00")["sess_news_in_blackout"] == 0
    assert row(f, "12:15")["sess_news_in_blackout"] == 1  # exactly 15 min before
    assert row(f, "12:30")["sess_news_min_since"] == 0
    assert row(f, "13:00")["sess_news_in_blackout"] == 1 and row(f, "13:05")["sess_news_in_blackout"] == 0
    # emergency at 15:00 is invisible before it happens: no "next event", no blackout, no min_since update
    for hm in ("14:55",):
        r = row(f, hm)
        assert math.isnan(r["sess_news_min_to_next"]) and r["sess_news_in_blackout"] == 0
        assert r["sess_news_min_since"] == 145
    assert row(f, "15:00")["sess_news_min_since"] == 0 and row(f, "15:00")["sess_news_in_blackout"] == 1
    assert row(f, "15:30")["sess_news_in_blackout"] == 1 and row(f, "15:35")["sess_news_in_blackout"] == 0
    assert math.isnan(row(f, "11:00")["sess_news_min_since"])


def test_news_tiers_are_parameters_and_match_news_features():
    f = news_frame(news_tiers={"NFP": (60, 5)})
    assert row(f, "11:30")["sess_news_in_blackout"] == 1 and row(f, "12:40")["sess_news_in_blackout"] == 0
    default = news_frame()
    ref = news.features(make_bars([FLAT] * 61, start=utc(2024, 7, 9, 11, 0))["ts_close"], EV)
    assert default["sess_news_in_blackout"].to_list() == [int(x) for x in ref["in_blackout"]]
    for ours, theirs in (("sess_news_min_to_next", "min_to_next_event"), ("sess_news_min_since", "min_since_event")):
        a = default[ours].fill_nan(None).to_list()
        assert a == ref[theirs].to_list()


def test_no_news_columns_without_events():
    assert not any(c.startswith("sess_news") for c in day(utc(2024, 7, 9, 0, 5), n=3).columns)


# ----------------------------------------------------------------------------- Gate 1 fixes
NYZ = ZoneInfo("America/New_York")


def ny(y, m, d, hh, mm=0):
    return dt.datetime(y, m, d, hh, mm, tzinfo=NYZ).astimezone(UTC)


def weeks(sundays, minutes=60, seed=0):
    """In-session-only bars: closes from Sun 17:00+tf to Fri 17:00 NY, one block per Sunday. Real-feed shape."""
    rng, p, frames = random.Random(seed), 1.10, []
    for sun in sundays:
        start, fri = ny(sun.year, sun.month, sun.day, 17) + dt.timedelta(minutes=minutes), sun + dt.timedelta(days=5)
        n = int((ny(fri.year, fri.month, fri.day, 17) - start).total_seconds() / 60 / minutes) + 1
        ohlc = []
        for _ in range(n):
            o = p
            p = o + rng.gauss(0, 0.0003)
            ohlc.append((o, max(o, p) + abs(rng.gauss(0, 0.0001)), min(o, p) - abs(rng.gauss(0, 0.0001)), p))
        frames.append(make_bars(ohlc, start=start, minutes=minutes))
    return pl.concat(frames)


# 5 weeks: US DST starts Sun Mar 10, UK on Sun Mar 31; Fri Mar 29 is the last FX day of March.
SUNDAYS = [dt.date(2024, 3, d) for d in (3, 10, 17, 24, 31)]


def h1_weeks():
    return weeks(SUNDAYS)


def test_dow_at_fx_day_close_keeps_its_day_in_session_bars():
    f = run_detector(SessionFeatures("M5"), weeks(SUNDAYS[:1], 5)).features
    dow = dict(zip(f["ts_close"].to_list(), f["sess_dow"].to_list()))
    assert dow[ny(2024, 3, 3, 17, 5)] == 0  # Sunday-open bar: Monday's FX day
    assert dow[ny(2024, 3, 4, 17)] == 0 and dow[ny(2024, 3, 4, 17, 5)] == 1  # Monday 17:00 close stays Monday
    assert dow[ny(2024, 3, 8, 16, 55)] == 4 and dow[ny(2024, 3, 8, 17)] == 4  # Friday close is Friday, never 5
    assert set(dow.values()) == {0, 1, 2, 3, 4}


def test_multiweek_contract_dst_and_transition_days():
    bars = h1_weeks()
    assert_detector_contract(lambda: SessionFeatures("H1"), bars, n_trials=4)
    res = run_detector(SessionFeatures("H1"), bars)
    asia = {e.attrs["session_date"]: e for s in res.steps for e in s.events}
    assert asia["2024-03-03"].known_at == ny(2024, 3, 4, 0) == utc(2024, 3, 4, 5)  # EST
    assert asia["2024-03-10"].known_at == ny(2024, 3, 11, 0) == utc(2024, 3, 11, 4)  # first session after the US shift
    assert asia["2024-03-10"].anchor_at == ny(2024, 3, 10, 20)
    f = res.features
    t = f["ts_close"].to_list()
    first_london: dict = {}
    for ts, v in zip(t, f["sess_kz_london"].to_list()):
        if v:
            first_london.setdefault(ts.date(), ts)
    assert first_london[dt.date(2024, 3, 4)] == utc(2024, 3, 4, 7) and first_london[dt.date(2024, 3, 11)] == utc(2024, 3, 11, 6)
    gap = dict(zip(t, f["sess_dst_gap"].to_list()))  # US on DST, UK not: Mar 10 .. Mar 31
    assert (gap[ny(2024, 3, 8, 12)], gap[ny(2024, 3, 12, 12)], gap[ny(2024, 4, 2, 12)]) == (0, 1, 0)
    rb = f.filter(pl.col("sess_in_rollover") == 1)
    assert ny(2024, 3, 8, 17) in rb["ts_close"].to_list() and ny(2024, 3, 12, 17) in rb["ts_close"].to_list()


def test_timeframe_guard_asian_range():
    for tf in ("M1", "M5", "M15", "M30", "H1"):
        SessionFeatures(tf)
    for tf in ("H2", "H4", "D"):
        with pytest.raises(ValueError, match="asian_range"):
            SessionFeatures(tf)
    with pytest.raises(ValueError):
        SessionFeatures("X5")
    d = SessionFeatures("H4", asian_range=False)  # opted out: no asian_range events, other features still produced
    res = run_detector(d, weeks(SUNDAYS[:2], 240))
    assert not [e for s in res.steps for e in s.events] and res.features["sess_dow"].n_unique() == 5
