import pytest

from tcn_alpha.config import OandaSettings
from tcn_alpha.data.oanda import OandaClient, OandaError

SETTINGS = OandaSettings(token="tok", account_id="acc")


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, headers, timeout):
        self.calls.append((url, dict(headers)))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def sleep(self, s):
        self.sleeps.append(s)
        self.now += s

    def clock(self):
        return self.now


def make(responses, **kw):
    t, c = FakeTransport(responses), FakeClock()
    client = OandaClient(SETTINGS, transport=t, sleep=c.sleep, clock=c.clock, **kw)
    return client, t, c


def test_url_and_headers():
    client, t, _ = make([(200, {}, b"{}")])
    r = client.fetch_candles("EUR_USD", "S5", 100, 200)
    url, headers = t.calls[0]
    assert url == "https://api-fxpractice.oanda.com/v3/instruments/EUR_USD/candles?price=BA&granularity=S5&from=100&to=200"
    assert headers["Authorization"] == "Bearer tok"
    assert headers["Accept-Datetime-Format"] == "UNIX"
    assert "tok" not in r.url
    assert (r.status, r.attempts) == (200, 1)


def test_retries_429_using_retry_after_then_succeeds():
    client, t, c = make([(429, {"Retry-After": "3"}, b""), (503, {}, b""), (200, {}, b"ok")])
    r = client.fetch_candles("EUR_USD", "S5", 0, 5)
    assert r.body == b"ok" and r.attempts == 3
    assert 3.0 in c.sleeps and 4.0 in c.sleeps  # Retry-After, then 2**2 backoff


def test_network_error_is_retried():
    client, _, _ = make([ConnectionError("reset"), (200, {}, b"ok")])
    assert client.fetch_candles("EUR_USD", "S5", 0, 5).attempts == 2


def test_client_error_raises_without_retry():
    client, t, _ = make([(400, {}, b'{"errorMessage":"bad"}')])
    with pytest.raises(OandaError, match="HTTP 400"):
        client.fetch_candles("EUR_USD", "S5", 0, 5)
    assert len(t.calls) == 1


def test_gives_up_after_max_attempts():
    client, t, _ = make([(503, {}, b"")] * 3, max_attempts=3)
    with pytest.raises(OandaError, match="gave up"):
        client.fetch_candles("EUR_USD", "S5", 0, 5)
    assert len(t.calls) == 3


def test_throttle_spaces_requests():
    client, _, c = make([(200, {}, b"")] * 3, max_rps=2.0)
    for _ in range(3):
        client.fetch_candles("EUR_USD", "S5", 0, 5)
    assert c.sleeps == [0.5, 0.5]


def test_rejects_empty_window():
    client, _, _ = make([])
    with pytest.raises(ValueError):
        client.fetch_candles("EUR_USD", "S5", 5, 5)


def test_tls_verification_failure_is_not_retried():
    import ssl
    import urllib.error

    err = urllib.error.URLError(ssl.SSLCertVerificationError(1, "unable to get local issuer certificate"))
    client, t, _ = make([err, (200, {}, b"ok")])
    with pytest.raises(OandaError, match="TLS certificate verification failed"):
        client.fetch_candles("EUR_USD", "S5", 0, 5)
    assert len(t.calls) == 1
