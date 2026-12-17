"""Minimal, polite OANDA v20 candles client (stdlib only).

Verified against the practice API (2026-12-17):
- `from` is inclusive, `to` is exclusive.
- With `Accept-Datetime-Format: UNIX`, candle times are strings of epoch seconds.
- Closed-market windows return `"candles": []` with HTTP 200.
"""

from __future__ import annotations

import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, Mapping

import certifi

from tcn_alpha.config import OandaSettings

# transport(url, headers, timeout) -> (status, response headers, body)
Transport = Callable[[str, Mapping[str, str], float], tuple[int, Mapping[str, str], bytes]]

RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_CANDLES_PER_REQUEST = 5000


class OandaError(RuntimeError):
    pass


# Verified TLS with certifi's CA bundle: python.org macOS builds ship without system CAs.
_SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def urllib_transport(url: str, headers: Mapping[str, str], timeout: float):
    req = urllib.request.Request(url, headers=dict(headers))
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_SSL_CONTEXT) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {}), e.read()


@dataclass
class FetchResult:
    url: str  # without credentials
    status: int
    body: bytes
    attempts: int


class OandaClient:
    def __init__(
        self,
        settings: OandaSettings,
        transport: Transport = urllib_transport,
        max_rps: float = 5.0,
        max_attempts: int = 6,
        timeout: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._settings = settings
        self._transport = transport
        self._min_interval = 1.0 / max_rps
        self._max_attempts = max_attempts
        self._timeout = timeout
        self._sleep = sleep
        self._clock = clock
        self._last_request = float("-inf")

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._settings.token}",
            "Accept-Datetime-Format": "UNIX",
            "User-Agent": "tcn-alpha-data/0.1",
        }

    def _throttle(self) -> None:
        wait = self._last_request + self._min_interval - self._clock()
        if wait > 0:
            self._sleep(wait)
        self._last_request = self._clock()

    def candles_url(self, instrument: str, granularity: str, start: int, end: int, price: str = "BA") -> str:
        query = urllib.parse.urlencode(
            {"price": price, "granularity": granularity, "from": str(start), "to": str(end)}
        )
        return f"{self._settings.base_url}/v3/instruments/{instrument}/candles?{query}"

    def get(self, url: str) -> FetchResult:
        """GET with throttling and exponential backoff on 429/5xx/network errors."""
        last_error = ""
        for attempt in range(1, self._max_attempts + 1):
            self._throttle()
            try:
                status, headers, body = self._transport(url, self._headers(), self._timeout)
            except urllib.error.URLError as e:
                if isinstance(e.reason, ssl.SSLCertVerificationError):
                    raise OandaError(f"TLS certificate verification failed for {url}: {e.reason}") from e
                status, headers, body, last_error = -1, {}, b"", repr(e)
            except (TimeoutError, ConnectionError) as e:
                status, headers, body, last_error = -1, {}, b"", repr(e)
            if 200 <= status < 300:
                return FetchResult(url, status, body, attempt)
            if status != -1 and status not in RETRY_STATUSES:
                raise OandaError(f"HTTP {status} for {url}: {body[:300]!r}")
            last_error = last_error if status == -1 else f"HTTP {status}"
            retry_after = {k.lower(): v for k, v in headers.items()}.get("retry-after")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else min(60.0, 2.0**attempt)
            self._sleep(delay)
        raise OandaError(f"gave up after {self._max_attempts} attempts ({last_error}) for {url}")

    def fetch_candles(self, instrument: str, granularity: str, start: int, end: int, price: str = "BA") -> FetchResult:
        """One [start, end) window in epoch seconds. Caller keeps windows <= 5000 candles."""
        if end <= start:
            raise ValueError("end must be after start")
        return self.get(self.candles_url(instrument, granularity, start, end, price))
