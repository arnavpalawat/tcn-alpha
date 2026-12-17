import datetime as dt
import gzip

import pytest

from tcn_alpha.data import fxcm

UTC = dt.timezone.utc
CSV = (
    "DateTime,BidOpen,BidHigh,BidLow,BidClose,AskOpen,AskHigh,AskLow,AskClose\n"
    "03/08/2015 21:00:00.000,1.083,1.08304,1.08265,1.08299,1.08329,1.08342,1.08286,1.08342\n"
    "03/08/2015 21:01:00.000,1.08299,1.08299,1.08289,1.08294,1.08342,1.08342,1.08305,1.08305\n"
)


def test_parse_close_label_and_mid():
    df = fxcm.parse(gzip.compress(CSV.encode()))
    assert df["ts_close"].to_list() == [dt.datetime(2015, 3, 8, 21, 1, tzinfo=UTC), dt.datetime(2015, 3, 8, 21, 2, tzinfo=UTC)]
    assert df["mid_c"].to_list()[0] == pytest.approx((1.08299 + 1.08342) / 2)


def test_parse_rejects_unexpected_columns():
    with pytest.raises(ValueError):
        fxcm.parse(gzip.compress(b"Time,Bid,Ask\n1,2,3\n"))


def test_sample_weeks_seeded_and_from_2012():
    a = fxcm.sample_weeks(range(2010, 2024))
    assert a == fxcm.sample_weeks(range(2010, 2024))
    assert [y for y, _ in a] == list(range(2012, 2024)) and all(3 <= w <= 49 for _, w in a)


def test_download_stores_validated_file_and_resumes(tmp_path):
    ok = lambda url, headers, timeout: (200, {}, gzip.compress(CSV.encode()))  # noqa: E731
    assert fxcm.download(tmp_path, "EURUSD", [(2015, 10)], transport=ok, sleep=lambda s: None)["fetched"] == 1
    assert (tmp_path / "external/fxcm/m1/EURUSD/2015/10.csv.gz").exists()
    assert fxcm.download(tmp_path, "EURUSD", [(2015, 10)], transport=ok, sleep=lambda s: None)["skipped"] == 1
    bad = lambda url, headers, timeout: (404, {}, b"")  # noqa: E731
    with pytest.raises(RuntimeError, match="HTTP 404"):
        fxcm.download(tmp_path, "EURUSD", [(2016, 11)], transport=bad, sleep=lambda s: None)
