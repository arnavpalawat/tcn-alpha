import datetime as dt
import json
import urllib.parse

import pytest

from tcn_alpha.config import OandaSettings
from tcn_alpha.data import raw
from tcn_alpha.data.oanda import OandaClient

NOW = lambda: dt.datetime(2026, 12, 17, tzinfo=dt.timezone.utc)  # noqa: E731


def candle(t):
    q = {"o": "1.1", "h": "1.2", "l": "1.0", "c": "1.1"}
    return {"complete": True, "volume": 1, "time": f"{t}.000000000", "bid": q, "ask": q}


class Server:
    """Fake OANDA: one candle at the start of every window."""

    def __init__(self, instrument="EUR_USD"):
        self.calls = 0
        self.instrument = instrument

    def __call__(self, url, headers, timeout):
        self.calls += 1
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        body = {"instrument": self.instrument, "granularity": q["granularity"][0],
                "candles": [candle(int(q["from"][0]))]}
        return 200, {}, json.dumps(body).encode()


def client(server):
    return OandaClient(OandaSettings(token="t", account_id="a"), transport=server, sleep=lambda s: None)


def test_window_seconds():
    assert raw.window_seconds("S5") == 6 * 3600
    assert raw.window_seconds("M1") == 24 * 3600


def test_download_store_and_resume(tmp_path):
    srv = Server()
    day = dt.date(2010, 1, 4)
    r = raw.download_day(client(srv), tmp_path, "EUR_USD", "S5", day, now=NOW)
    assert (r.candles, r.skipped, srv.calls) == (4, False, 4)
    doc = raw.read_day(tmp_path, "EUR_USD", "S5", day)
    assert [w["from"] for w in doc["windows"]] == [1262563200 + i * 21600 for i in range(4)]
    assert json.loads(doc["windows"][0]["body"])["candles"][0]["time"] == "1262563200.000000000"
    again = raw.download_day(client(srv), tmp_path, "EUR_USD", "S5", day, now=NOW)
    assert again.skipped and srv.calls == 4  # resume: no new requests


def test_incomplete_day_is_redownloaded(tmp_path):
    day = dt.date(2010, 1, 4)
    data_path, meta_path = raw.day_paths(tmp_path, "EUR_USD", "S5", day)
    data_path.parent.mkdir(parents=True)
    data_path.write_bytes(b"partial")  # data without meta = interrupted run
    assert raw.read_day(tmp_path, "EUR_USD", "S5", day) is None
    srv = Server()
    assert not raw.download_day(client(srv), tmp_path, "EUR_USD", "S5", day, now=NOW).skipped
    assert meta_path.exists()


def test_tampered_file_fails_verification(tmp_path):
    day = dt.date(2010, 1, 4)
    raw.download_day(client(Server()), tmp_path, "EUR_USD", "S5", day, now=NOW)
    data_path, _ = raw.day_paths(tmp_path, "EUR_USD", "S5", day)
    data_path.write_bytes(data_path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="hash mismatch"):
        raw.read_day(tmp_path, "EUR_USD", "S5", day)


def test_refuses_unclosed_day(tmp_path):
    with pytest.raises(ValueError, match="not closed"):
        raw.download_day(client(Server()), tmp_path, "EUR_USD", "S5", dt.date(2026, 12, 17), now=NOW)


def test_rejects_mismatched_response(tmp_path):
    with pytest.raises(ValueError, match="does not match"):
        raw.download_day(client(Server("GBP_USD")), tmp_path, "EUR_USD", "S5", dt.date(2010, 1, 4), now=NOW)
    assert raw.read_day(tmp_path, "EUR_USD", "S5", dt.date(2010, 1, 4)) is None
