import datetime as dt

import polars as pl

from tcn_alpha.data import candles, qa

UTC = dt.timezone.utc


def frame(times, mids=None, spreads=None):
    n = len(times)
    mids = mids or [1.1] * n
    spreads = spreads or [0.0001] * n
    rows = []
    for t, m, s in zip(times, mids, spreads):
        b, a = m - s / 2, m + s / 2
        rows.append({"ts": t, **{f"bid_{k}": b for k in "ohlc"}, **{f"ask_{k}": a for k in "ohlc"}, "volume": 1})
    return candles.with_flags(pl.DataFrame(rows).with_columns(pl.col("ts").cast(pl.Datetime("us", "UTC"))))


def every(start, minutes, step_s=60):
    return [start + dt.timedelta(seconds=i * step_s) for i in range(minutes * 60 // step_s)]


def test_pip_size():
    assert qa.pip_size("USD_JPY") == 0.01 and qa.pip_size("EUR_USD") == 0.0001


def test_prepare_regimes_and_offsession():
    p = qa.prepare(frame([dt.datetime(2010, 1, 4, 12, tzinfo=UTC), dt.datetime(2010, 7, 6, 12, tzinfo=UTC),
                          dt.datetime(2010, 3, 20, 12, tzinfo=UTC),  # US DST on, EU not yet
                          dt.datetime(2010, 1, 9, 12, tzinfo=UTC)]), "EUR_USD")  # Saturday
    by_ts = dict(zip(p["ts"].dt.day().to_list(), p["regime"].to_list()))
    assert by_ts == {4: "winter", 6: "summer", 20: "mixed", 9: "winter"}
    assert p.filter(pl.col("ts").dt.day() == 9)["off_session"].item() is True
    assert p["spread_pips"].to_list()[0] == 1.0


def test_gaps_report_midweek_outage_not_weekend():
    t0 = dt.datetime(2010, 1, 6, 12, tzinfo=UTC)  # Wednesday
    times = every(t0, 60) + every(t0 + dt.timedelta(hours=3), 60)  # 2h outage
    fri = dt.datetime(2010, 1, 8, 21, tzinfo=UTC)
    times += every(fri, 30) + every(dt.datetime(2010, 1, 10, 22, tzinfo=UTC), 30)  # normal weekend
    g = qa.gaps(qa.prepare(frame(times), "EUR_USD"))
    starts = g["gap_start"].to_list()
    assert t0 + dt.timedelta(minutes=59) in starts  # the 2h outage
    assert t0 + dt.timedelta(hours=4, minutes=-1) in starts  # Wed->Fri hole in this synthetic data is real
    assert not any(s >= fri for s in starts)  # Friday-close -> Sunday-open is not a gap
    assert g.filter(pl.col("gap_start") == t0 + dt.timedelta(minutes=59))["minutes"].item() == 121


def test_spike_detected_and_normal_noise_not():
    t0 = dt.datetime(2010, 1, 6, 12, tzinfo=UTC)
    mids = [1.1 + 0.00001 * (i % 3) for i in range(300)]
    mids[150] = 1.1 + 0.0050  # 50-pip one-candle spike
    s = qa.spikes(qa.prepare(frame(every(t0, 300 * 5 // 60, step_s=5), mids), "EUR_USD"))
    assert s.height == 1 and s["dev_pips"].item() > 45


def test_dst_lag_recovers_minus_60_and_flags_fixed_offset():
    def year(summer_shift):
        times, spreads = [], []
        for start, shift in ((dt.datetime(2011, 1, 10, tzinfo=UTC), 0), (dt.datetime(2011, 7, 11, tzinfo=UTC), summer_shift)):
            for i in range(5 * 1440):  # Mon-Fri minutes
                t = start + dt.timedelta(minutes=i)
                m = (t.hour * 60 + t.minute + shift) % 1440
                times.append(t)
                spreads.append(0.0001 * (1 + 8 * (1260 <= m < 1335) + (m % 97) / 97))  # wide window + texture
        return qa.dst_lag(qa.prepare(frame(times, spreads=spreads), "EUR_USD"))

    good = year(60)  # summer events happen 60 min earlier in UTC
    assert good["lag_minutes"].item() == -60 and good["ok"].item()
    bad = year(0)  # e.g. timestamps stored at a fixed offset
    assert bad["lag_minutes"].item() == 0 and not bad["ok"].item()


def test_daily_counts_flags_thin_day():
    days = [dt.datetime(2010, 1, d, 12, tzinfo=UTC) for d in (4, 5, 6)]
    times = every(days[0], 120) + every(days[1], 120) + every(days[2], 5)
    d = qa.daily_counts(qa.prepare(frame(times), "EUR_USD"))
    assert d["low"].to_list() == [False, False, True]


def test_gap_next_to_offsession_quote_is_ignored():
    fri_close = dt.datetime(2010, 1, 8, 21, 59, tzinfo=UTC)  # 16:59 NY
    stray = dt.datetime(2010, 1, 8, 22, 48, tzinfo=UTC)      # 17:48 NY, after close
    times = every(fri_close - dt.timedelta(minutes=30), 31) + [stray]
    assert qa.gaps(qa.prepare(frame(times), "EUR_USD")).height == 0


def test_daily_counts_drops_days_cut_by_range():
    times = every(dt.datetime(2010, 1, 5, 12, tzinfo=UTC), 60) + every(dt.datetime(2010, 1, 6, 12, tzinfo=UTC), 60)
    d = qa.daily_counts(qa.prepare(frame(times), "EUR_USD"), end=dt.datetime(2010, 1, 6, 12, 30, tzinfo=UTC))
    assert d["trading_date"].to_list() == [dt.date(2010, 1, 5)]
