import datetime as dt
import lzma

import pytest

from tcn_alpha.config import data_dir
from tcn_alpha.data import dukascopy

H = dt.datetime(2010, 1, 4, 8, tzinfo=dt.timezone.utc)


def blob(records):
    return lzma.compress(b"".join(dukascopy.RECORD.pack(*r) for r in records), format=lzma.FORMAT_ALONE)


def test_zero_based_month_in_path():
    assert dukascopy.rel_path("EURUSD", H) == "EURUSD/2010/00/04/08h_ticks.bi5"
    assert dukascopy.rel_path("EURUSD", dt.datetime(2010, 12, 31, 23)) == "EURUSD/2010/11/31/23h_ticks.bi5"


def test_decode_and_m1():
    b = blob([(1000, 143045, 143038, 2.5, 2.3), (61000, 143100, 143090, 1.0, 1.0), (119999, 143200, 143190, 1.0, 1.0)])
    t = dukascopy.decode(b, "EURUSD", H)
    assert t["ts"].to_list()[0] == H + dt.timedelta(seconds=1)
    assert t["ask"].to_list()[0] == pytest.approx(1.43045) and t["bid"].to_list()[0] == pytest.approx(1.43038)
    m = dukascopy.to_m1(t)
    assert m["ts_close"].to_list() == [H + dt.timedelta(minutes=1), H + dt.timedelta(minutes=2)]
    assert m["mid_c"].to_list()[1] == pytest.approx((1.432 + 1.4319) / 2)


def test_jpy_point_and_empty_hour():
    t = dukascopy.decode(blob([(0, 92345, 92340, 1.0, 1.0)]), "USDJPY", H)
    assert t["bid"].item() == pytest.approx(92.340)
    assert dukascopy.decode(b"", "EURUSD", H).height == 0


def test_rejects_corrupt_records():
    with pytest.raises(ValueError):
        dukascopy.decode(lzma.compress(b"\x00" * 21, format=lzma.FORMAT_ALONE), "EURUSD", H)
    with pytest.raises(ValueError, match="beyond the hour"):
        dukascopy.decode(blob([(3_600_000, 1, 1, 1.0, 1.0)]), "EURUSD", H)


def test_downloader_stops_politely_and_resumes(tmp_path):
    calls = []

    def refusing(url, headers, timeout):
        calls.append(url)
        return 429, {}, b""

    with pytest.raises(RuntimeError, match="stopping politely"):
        dukascopy.download_hours(tmp_path, "EURUSD", [H], transport=refusing, sleep=lambda s: None)
    assert len(calls) == 5

    ok = lambda url, headers, timeout: (200, {}, blob([(0, 143045, 143038, 1.0, 1.0)]))  # noqa: E731
    assert dukascopy.download_hours(tmp_path, "EURUSD", [H], transport=ok, sleep=lambda s: None)["fetched"] == 1
    assert dukascopy.download_hours(tmp_path, "EURUSD", [H], transport=ok, sleep=lambda s: None)["skipped"] == 1


def test_real_file_if_present():
    p = data_dir() / "external" / "dukascopy" / "EURUSD/2010/00/04/08h_ticks.bi5"
    if not p.exists():
        pytest.skip("reference file not downloaded")
    t = dukascopy.decode(p.read_bytes(), "EURUSD", H)
    assert t.height == 1518 and (t["ask"] >= t["bid"]).all() and t["ts"].is_sorted()


def test_timeouts_count_as_refusals(tmp_path):
    import urllib.error

    def timing_out(url, headers, timeout):
        raise urllib.error.URLError("timed out")

    with pytest.raises(RuntimeError, match="timed out 5 times"):
        dukascopy.download_hours(tmp_path, "EURUSD", [H], transport=timing_out, sleep=lambda s: None)
