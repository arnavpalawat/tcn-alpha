import datetime as dt
import json
import ssl
import urllib.error

import polars as pl
import pytest

from tcn_alpha.config import OandaSettings
from tcn_alpha.live import feed
from tcn_alpha.live.feed import FeedHealth, Heartbeat, Price, PriceStream, parse_line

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
WED = dt.datetime(2026, 12, 16, 12, 0, 0, tzinfo=UTC)  # in session
SAT = dt.datetime(2026, 12, 19, 12, 0, 0, tzinfo=UTC)  # off session


def mk(inst="EUR_USD", t=WED, bid=1.07251, ask=1.07271, tradeable=True):
    return Price(inst, t, bid, ask, tradeable)


def profile(p99, t=WED):
    # one row for the winter regime at t's UTC minute
    return pl.DataFrame({"regime": ["winter"], "utc_minute": [t.hour * 60 + t.minute], "p99": [p99]},
                        schema={"regime": pl.Utf8, "utc_minute": pl.Int32, "p99": pl.Float64})


def after(t, s):
    return t + dt.timedelta(seconds=s)


def test_healthy_baseline():
    h = FeedHealth(["EUR_USD"], {"EUR_USD": profile(3.0)})
    h.on_message(mk(), WED)
    assert h.status(after(WED, 5)) == feed.Health(True, ())


def test_no_messages_is_gap():
    assert FeedHealth(["EUR_USD"]).status(WED).reasons == ("stream_gap",)


def test_stream_gap():
    h = FeedHealth(["EUR_USD"])
    h.on_message(mk(), WED)
    assert h.status(after(WED, 20)).ok
    st = h.status(after(WED, 21))
    assert not st.ok and "stream_gap" in st.reasons


def test_stale_price_in_session_with_heartbeats():
    h = FeedHealth(["EUR_USD", "GBP_USD"])
    h.on_message(mk(), WED)
    h.on_message(mk("GBP_USD"), WED)
    for s in range(5, 62, 5):
        h.on_message(Heartbeat(after(WED, s)), after(WED, s))
    h.on_message(mk("GBP_USD", after(WED, 60)), after(WED, 60))
    st = h.status(after(WED, 61))
    assert st.reasons == ("stale:EUR_USD",)


def test_not_stale_off_session():
    h = FeedHealth(["EUR_USD"])
    h.on_message(mk(t=SAT), SAT)
    h.on_message(Heartbeat(after(SAT, 100)), after(SAT, 100))
    assert h.status(after(SAT, 101)).ok


def test_wide_spread_against_profile():
    h = FeedHealth(["EUR_USD"], {"EUR_USD": profile(3.1)})
    h.on_message(mk(bid=1.0700, ask=1.07062), WED)  # 6.2 pips
    st = h.status(after(WED, 1))
    assert st.reasons == ("spread:EUR_USD 6.2>3.1pips",)
    h.on_message(mk(bid=1.0700, ask=1.07030), after(WED, 2))  # 3.0 pips
    assert h.status(after(WED, 3)).ok


def test_no_profile_row_not_flagged():
    h = FeedHealth(["EUR_USD"], {"EUR_USD": profile(1.0).with_columns(pl.lit("summer").alias("regime"))})
    h.on_message(mk(bid=1.0700, ask=1.0720), WED)
    assert h.status(after(WED, 1)).ok


def test_not_tradeable_flagged_and_not_stale():
    h = FeedHealth(["EUR_USD"])
    h.on_message(mk(tradeable=False), WED)
    h.on_message(Heartbeat(after(WED, 70)), after(WED, 70))
    assert h.status(after(WED, 71)).reasons == ("not_tradeable:EUR_USD",)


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
