import datetime as dt
import json
import ssl
import urllib.error

import polars as pl
import pytest

from tcn_alpha.config import OandaSettings
from tcn_alpha.live import feed
from tcn_alpha.live.feed import Heartbeat, Price, PriceStream, parse_line

UTC = dt.timezone.utc
TOKEN = "SECRET-TOKEN-123"


def price_line(inst="EUR_USD", t="1797548219.752263051", bid="1.07251", ask="1.07277", **extra):
    d = {"type": "PRICE", "time": t, "bids": [{"price": bid, "liquidity": 1}, {"price": "1.0", "liquidity": 1}],
         "asks": [{"price": ask, "liquidity": 1}], "status": "tradeable", "tradeable": True, "instrument": inst}
    d.update(extra)
    return json.dumps(d)


HB = '{"type":"HEARTBEAT","time":"1797548225.000000000"}'


def test_parse_price():
    p = parse_line(price_line().encode())
    assert isinstance(p, Price)
    assert (p.instrument, p.bid, p.ask, p.tradeable) == ("EUR_USD", 1.07251, 1.07277, True)
    assert p.ts == dt.datetime.fromtimestamp(1797548219, UTC).replace(microsecond=752263)
    assert p.ts.tzinfo is not None
    assert p.spread == pytest.approx(0.00026) and p.mid == pytest.approx(1.07264)


def test_parse_tradeable_fallback_to_status():
    d = json.loads(price_line(status="non-tradable"))
    del d["tradeable"]
    assert parse_line(json.dumps(d)).tradeable is False


def test_parse_heartbeat_unknown_and_bad():
    hb = parse_line(HB)
    assert isinstance(hb, Heartbeat) and hb.ts == dt.datetime.fromtimestamp(1797548225, UTC)
    assert parse_line('{"type":"WHATEVER"}') is None
    with pytest.raises(ValueError):
        parse_line("{not json")
    with pytest.raises(ValueError):
        parse_line('{"type":"PRICE","time":"1.0"}')


def settings(env="practice"):
    return OandaSettings(token=TOKEN, account_id="001-001", env=env)


def test_stream_reconnects_with_backoff_and_hides_token():
    calls = []

    def opener():
        calls.append(1)
        n = len(calls)
        if n == 1:
            yield price_line()
            raise ConnectionError("reset")
        if n in (2, 3):
            raise TimeoutError("timed out")
        yield "garbage"
        yield HB
        yield price_line("GBP_USD")

    sleeps = []
    s = PriceStream(settings(), ["EUR_USD", "GBP_USD"], opener=opener, sleep=sleeps.append, max_reconnects=3)
    msgs = list(s)
    assert [type(m).__name__ for m in msgs] == ["Price", "Heartbeat", "Price"]
    assert msgs[2].instrument == "GBP_USD"
    assert s.reconnects == 4 and s.bad_lines == 1
    assert sleeps == [1.0, 2.0, 4.0]  # doubles while failing; reset only after a message
    assert TOKEN not in repr(s) and TOKEN not in str(s) and TOKEN not in repr(vars(s)).replace(repr(s._opener), "")


def test_backoff_capped_and_host_by_env():
    sleeps = []

    def opener():
        raise ConnectionError

    s = PriceStream(settings("live"), ["EUR_USD"], opener=opener, sleep=sleeps.append, max_reconnects=9)
    assert list(s) == []
    assert max(sleeps) == feed.MAX_BACKOFF_S == 60.0
    assert s.url.startswith("https://stream-fxtrade.oanda.com/v3/accounts/001-001/pricing/stream?instruments=EUR_USD")
    assert PriceStream(settings(), ["EUR_USD"], opener=opener).url.startswith("https://stream-fxpractice.")


# ---- FeedHealth ----
@pytest.mark.parametrize("err, fatal", [
    (urllib.error.HTTPError("u", 401, "Unauthorized", {}, None), True),
    (urllib.error.HTTPError("u", 403, "Forbidden", {}, None), True),
    (urllib.error.URLError(ssl.SSLCertVerificationError(1, "bad cert")), True),
    (urllib.error.HTTPError("u", 429, "Too Many", {}, None), False),
    (urllib.error.HTTPError("u", 503, "Unavailable", {}, None), False),
    (ConnectionError("reset"), False),
])
def test_only_transient_errors_are_retried(err, fatal):
    from tcn_alpha.config import OandaSettings
    from tcn_alpha.live import feed

    calls = []

    def opener():
        calls.append(1)
        raise err

    s = feed.PriceStream(OandaSettings(token="t", account_id="a"), ["EUR_USD"], opener=opener, sleep=lambda x: None, max_reconnects=2)
    if fatal:
        with pytest.raises(feed.StreamError):
            list(s)
        assert len(calls) == 1
    else:
        assert list(s) == [] and len(calls) == 3
