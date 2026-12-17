import datetime as dt
import random

import polars as pl
import pytest

from tcn_alpha.data import bars, candles

UTC = dt.timezone.utc


def s5(times, price=1.1, spread=0.0001):
    """S5 candles at given UTC datetimes; bid OHLC = p, p+.001, p-.001, p+.0005."""
    rows = []
    for i, t in enumerate(times):
        p = price + i * 0.0001
        b = (p, p + 0.001, p - 0.001, p + 0.0005)
        rows.append({"ts": t, **{f"bid_{k}": v for k, v in zip("ohlc", b)},
                     **{f"ask_{k}": v + spread for k, v in zip("ohlc", b)}, "volume": 2})
    df = pl.DataFrame(rows).with_columns(pl.col("ts").cast(pl.Datetime("us", "UTC")))
    return candles.with_flags(df)


def u(*a):
    return dt.datetime(*a, tzinfo=UTC)


def closes(df, tf):
    return bars.make_bars(df, tf)["ts_close"].to_list()


def test_m1_aggregation_and_close_label():
    df = s5([u(2010, 1, 4, 10, 0, 0), u(2010, 1, 4, 10, 0, 55), u(2010, 1, 4, 10, 1, 0)])
    b = bars.make_bars(df, "M1")
    assert b["ts_close"].to_list() == [u(2010, 1, 4, 10, 1), u(2010, 1, 4, 10, 2)]
    first = b.row(0, named=True)
    assert first["bid_o"] == pytest.approx(1.1) and first["bid_c"] == pytest.approx(1.1006)
    assert first["bid_h"] == pytest.approx(1.1011) and first["bid_l"] == pytest.approx(1.099)
    assert first["n_s5"] == 2 and first["volume"] == 4
    assert first["spread_mean"] == pytest.approx(0.0001)
    assert first["mid_o"] == pytest.approx(1.10005)


def test_h4_follows_ny_clock_across_dst():
    winter = s5([u(2010, 1, 4, 22, 30)])  # 17:30 EST
    summer = s5([u(2010, 7, 5, 21, 30)])  # 17:30 EDT
    assert closes(winter, "H4") == [u(2010, 1, 5, 2)]
    assert closes(summer, "H4") == [u(2010, 7, 6, 1)]
    assert bars.make_bars(winter, "H4")["ts_open"].to_list() == [u(2010, 1, 4, 22)]


def test_daily_and_weekly_boundaries():
    df = s5([
        u(2010, 1, 3, 17, 53),  # Sunday 12:53 NY, pre-open -> Monday
        u(2010, 1, 4, 12, 0),   # Monday 07:00 NY
        u(2010, 1, 4, 23, 0),   # Monday 18:00 NY -> Tuesday
        u(2010, 1, 8, 21, 30),  # Friday 16:30 NY
        u(2010, 1, 8, 22, 30),  # Friday 17:30 NY -> next Monday
    ])
    # pre-open Sunday and post-close Friday quotes are outside the FX week (D5): in no bar at all
    assert closes(df, "D") == [u(2010, 1, 4, 22), u(2010, 1, 5, 22), u(2010, 1, 8, 22)]
    assert bars.make_bars(df, "D")["n_s5"].to_list() == [1, 1, 1]
    assert closes(df, "W") == [u(2010, 1, 8, 22)]
    assert bars.make_bars(df, "W")["ts_open"].to_list()[0] == u(2010, 1, 3, 22)
    for tf in bars.TIMEFRAMES:
        assert bars.make_bars(df, tf)["n_s5"].sum() == 3


def test_fall_back_day_h4_spans_both_one_oclocks():
    # 2010-11-07: 01:00-02:00 EDT then 01:00-02:00 EST; 05:00 EST close = 10:00 UTC
    # (market closed then, so make_bars drops these rows; the bucket boundaries must still be right)
    df = s5([u(2010, 11, 7, 5, 30), u(2010, 11, 7, 6, 30), u(2010, 11, 7, 9, 30)])
    b = bars.bucket(df, "H4")
    assert set(b["ts_close"].to_list()) == {u(2010, 11, 7, 10)}
    assert set(b["ts_open"].to_list()) == {u(2010, 11, 7, 5)}
    assert bars.make_bars(df, "H4").height == 0


@pytest.mark.parametrize("tf", bars.TIMEFRAMES)
def test_no_bar_contains_its_future_through_dst(tf):
    rng = random.Random(7)
    base = u(2010, 3, 10)
    times = sorted({base + dt.timedelta(seconds=5 * rng.randrange(0, 12 * 17280 * 30)) for _ in range(4000)})
    frame = s5(times)
    b = bars.make_bars(frame, tf)  # make_bars asserts the invariant itself
    assert b["n_s5"].sum() == frame.filter(~bars.off_session_expr()).height
    assert b["ts_close"].is_sorted() and b["ts_close"].is_unique().all()


def test_future_leak_guard_fires(monkeypatch):
    real = bars.bucket
    monkeypatch.setattr(bars, "bucket", lambda df, tf: real(df, tf).with_columns(
        pl.col("ts_close").dt.offset_by("-1m")))  # labels a bar one minute too early
    with pytest.raises(AssertionError, match="after its close"):
        bars.make_bars(s5([u(2010, 1, 4, 10, 0, 30)]), "M1")


def test_fall_back_sunday_h4_close_at_ambiguous_one_am():
    # 2010-11-07 00:30 EDT = 04:30 UTC sits in the 21:00->01:00 bar, which closes at the FIRST 01:00 (05:00 UTC)
    late_sat = s5([u(2010, 11, 6, 21, 0)])  # Saturday 17:00 EDT: off-session, excluded, but bucket() must not raise
    assert bars.make_bars(late_sat, "H4").height == 0
    b = bars.bucket(s5([u(2010, 11, 7, 4, 30)]), "H4")
    assert b["ts_close"].to_list() == [u(2010, 11, 7, 5)]
    assert b["ts_open"].to_list() == [u(2010, 11, 7, 1)]


def test_off_session_definition():
    ts = pl.Series([u(2010, 1, 3, 21, 59), u(2010, 1, 3, 22, 0), u(2010, 1, 8, 21, 59), u(2010, 1, 8, 22, 0)]).cast(pl.Datetime("us", "UTC"))
    assert pl.DataFrame({"ts": ts}).select(bars.off_session_expr())["ts"].to_list() == [True, False, False, True]


def test_build_year_files_by_ts_close_year(tmp_path, monkeypatch):
    # an H1 bar closing exactly at 2024-01-01 00:00 UTC belongs to the 2024 file, never 2023
    times = [u(2023, 12, 29, 21, 30), u(2023, 12, 31, 23, 30), u(2024, 1, 2, 12, 0)]
    data = s5(times)
    monkeypatch.setattr(bars.candles, "load", lambda root, inst, g, lo, hi: data.filter(
        (pl.col("ts").dt.date() >= lo) & (pl.col("ts").dt.date() < hi)))
    bars.build_year(tmp_path, "EUR_USD", 2023)
    bars.build_year(tmp_path, "EUR_USD", 2024)
    h23 = pl.read_parquet(bars.bars_path(tmp_path, "EUR_USD", "H1", 2023))["ts_close"].to_list()
    h24 = pl.read_parquet(bars.bars_path(tmp_path, "EUR_USD", "H1", 2024))["ts_close"].to_list()
    assert u(2024, 1, 1, 0) in h24 and u(2024, 1, 1, 0) not in h23
    assert all(t.year == 2023 for t in h23) and all(t.year == 2024 for t in h24)
