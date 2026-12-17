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
