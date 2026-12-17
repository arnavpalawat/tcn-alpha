import datetime as dt

import polars as pl
import pytest

from tcn_alpha.data import crosscheck

UTC = dt.timezone.utc


def m1(start, mids):
    ts = [start + dt.timedelta(minutes=i + 1) for i in range(len(mids))]
    return pl.DataFrame({"ts_close": ts, "mid_c": mids}).with_columns(pl.col("ts_close").cast(pl.Datetime("us", "UTC")))


def test_offset_and_outliers_are_measured():
    t0 = dt.datetime(2010, 1, 4, 12, tzinfo=UTC)
    ours = m1(t0, [1.1 + 0.00002] * 100)          # OANDA 0.2 pip above the reference
    ref_mids = [1.1] * 100
    ref_mids[50] = 1.1 - 0.0010                    # one 10-pip disagreement
    ref = m1(t0 + dt.timedelta(minutes=-10), [1.1] * 10 + ref_mids)  # reference starts earlier
    s, per_day = crosscheck.compare(ours, ref, pip=0.0001)
    assert s["matched_minutes"] == 100 and s["ref_minutes"] == 110
    assert s["coverage_of_ref"] == pytest.approx(100 / 110, abs=1e-4)
    assert s["median_diff_pips"] == pytest.approx(0.2)
    assert s["share_over_threshold"] == pytest.approx(0.01)
    assert per_day["minutes_over_threshold"].to_list() == [1]


def test_best_shift_detects_clock_offset():
    t0 = dt.datetime(2010, 1, 4, 12, tzinfo=UTC)
    mids = [1.1 + 0.0001 * ((i * 7919) % 13) for i in range(200)]  # aperiodic-ish path
    ours = m1(t0, mids)
    assert crosscheck.best_shift(ours, m1(t0, mids), 0.0001)[0] == 0
    late = m1(t0 + dt.timedelta(minutes=2), mids)  # reference clock 2 minutes late
    assert crosscheck.best_shift(ours, late, 0.0001)[0] == -2


def test_sample_weeks_reproducible_mondays():
    until = dt.date(2012, 3, 1)
    a = crosscheck.sample_weeks(range(2010, 2013), until)
    assert a == crosscheck.sample_weeks(range(2010, 2013), until)
    assert [d.year for d in a] == [2010, 2011, 2012] and all(d.weekday() == 0 for d in a)
    assert a[-1] + dt.timedelta(days=5) <= until  # no unfinished week
