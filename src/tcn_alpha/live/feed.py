"""Live OANDA pricing feed: parsing, a reconnecting stream, and the feed-health kill rule.

Wire format (verified 2026-12-17): newline-delimited JSON; PRICE and HEARTBEAT objects, times as
epoch-second strings with ns digits (header `Accept-Datetime-Format: UNIX`). Best bid/ask is
bids[0]/asks[0]; `tradeable` falls back to status == "tradeable" on old payloads.

FeedHealth implements decision Q4: halt on stale prices, stream gaps, or spreads above the
profile p99 for the minute. Rules (all thresholds are constructor params):
- stream_gap: no message of any kind (price or heartbeat) for > gap_s (20 s), or none ever seen.
- stale:<I>: instrument has had no price for > stale_s (60 s) while its last price was tradeable
  and the market is in session (bars.off_session_expr semantics). Off-session is never stale.
- spread:<I>: last price's spread in pips > profile p99 for its UTC minute/regime. No profile row
  means not flagged.
- not_tradeable:<I>: the instrument's last price said tradeable=False.
Time is the caller's `now` (arrival clock); price `ts` is only used to key the spread profile.
"""

from __future__ import annotations

import datetime as dt
import json
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Mapping

import polars as pl

from tcn_alpha.config import OandaSettings
from tcn_alpha.data import bars, qa, spreads
from tcn_alpha.data.oanda import _SSL_CONTEXT

STREAM_HOSTS = {
    "practice": "https://stream-fxpractice.oanda.com",
    "live": "https://stream-fxtrade.oanda.com",
}
MAX_BACKOFF_S = 60.0
READ_TIMEOUT_S = 30.0  # heartbeats arrive ~every 5 s, so silence this long means a dead socket


@dataclass(frozen=True)
class Price:
    instrument: str
    ts: dt.datetime  # tz-aware UTC
    bid: float
    ask: float
    tradeable: bool

    @property
    def spread(self) -> float:
        return self.ask - self.bid

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2


@dataclass(frozen=True)
class Heartbeat:
    ts: dt.datetime


def _parse_time(s: str) -> dt.datetime:
    """'1797548219.752263051' -> UTC datetime (integer maths, no float rounding)."""
    sec, _, frac = str(s).partition(".")
    micro = int(frac.ljust(9, "0")[:6])
    return dt.datetime.fromtimestamp(int(sec), dt.timezone.utc).replace(microsecond=micro)


def parse_line(line: bytes | str) -> Price | Heartbeat | None:
    """Parse one stream line. Unknown message types -> None; malformed JSON -> ValueError."""
    try:
        obj = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"malformed stream line: {e}") from None
    if not isinstance(obj, dict):
        raise ValueError("stream line is not a JSON object")
    kind = obj.get("type")
    try:
        if kind == "HEARTBEAT":
            return Heartbeat(ts=_parse_time(obj["time"]))
        if kind == "PRICE":
            tradeable = obj["tradeable"] if "tradeable" in obj else obj.get("status") == "tradeable"
            return Price(
                instrument=obj["instrument"], ts=_parse_time(obj["time"]),
                bid=float(obj["bids"][0]["price"]), ask=float(obj["asks"][0]["price"]),
                tradeable=bool(tradeable),
            )
    except (KeyError, IndexError, TypeError) as e:
        raise ValueError(f"malformed {kind} message: {type(e).__name__} {e}") from None
    return None


Opener = Callable[[], Iterable[bytes | str]]


class StreamError(RuntimeError):
    """Non-transient stream failure (bad credentials, TLS verification, client error): never retried."""


def _fatal(e: OSError) -> str | None:
    """Reason string if reconnecting cannot help; None for transient errors (network, 429, 5xx)."""
    if isinstance(e, urllib.error.HTTPError):
        return None if e.code == 429 or e.code >= 500 else f"HTTP {e.code} from pricing stream (check token/account)"
    reason = getattr(e, "reason", e)
    if isinstance(reason, ssl.SSLCertVerificationError) or isinstance(e, ssl.SSLCertVerificationError):
        return f"TLS certificate verification failed: {reason}"
    return None


class PriceStream:
    """Iterate parsed messages from a line source, reconnecting with exponential backoff.

    Disconnects (the source raising OSError/ConnectionError/TimeoutError, or ending) increment
    `reconnects`, sleep 1, 2, 4 ... capped at 60 s (reset after a message arrives), and reopen.
    Unparseable lines are skipped and counted in `bad_lines`. `max_reconnects` bounds the loop
    (None = forever). The token only ever lives in the default opener's request header.
    """

    def __init__(self, settings: OandaSettings, instruments: Iterable[str], *,
                 opener: Opener | None = None, sleep: Callable[[float], None] = time.sleep,
                 max_reconnects: int | None = None):
        self.instruments = list(instruments)
        self.reconnects = 0
        self.bad_lines = 0
        self._env = settings.env
        self._account_id = settings.account_id
        self._sleep = sleep
        self._max_reconnects = max_reconnects
        self._opener = opener or self._urllib_opener(settings.token)

    @property
    def url(self) -> str:
        q = urllib.parse.urlencode({"instruments": ",".join(self.instruments)}, safe=",")
        return f"{STREAM_HOSTS[self._env]}/v3/accounts/{self._account_id}/pricing/stream?{q}"

    def _urllib_opener(self, token: str) -> Opener:
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept-Datetime-Format": "UNIX",
            "User-Agent": "tcn-alpha-live/0.1",
        }

        def open_stream() -> Iterator[bytes]:
            req = urllib.request.Request(self.url, headers=headers)
            with urllib.request.urlopen(req, timeout=READ_TIMEOUT_S, context=_SSL_CONTEXT) as resp:
                yield from resp

        return open_stream

    def __iter__(self) -> Iterator[Price | Heartbeat]:
        failures = 0
        while True:
            try:
                for line in self._opener():
                    if not line.strip():
                        continue
                    try:
                        msg = parse_line(line)
                    except ValueError:
                        self.bad_lines += 1
                        continue
                    failures = 0
                    if msg is not None:
                        yield msg
            except OSError as e:  # ConnectionError, TimeoutError, URLError, HTTPError, ssl errors
                fatal = _fatal(e)
                if fatal:
                    raise StreamError(fatal) from e
            self.reconnects += 1
            if self._max_reconnects is not None and self.reconnects > self._max_reconnects:
                return
            self._sleep(min(MAX_BACKOFF_S, 2.0 ** failures))
            failures += 1


@dataclass(frozen=True)
class Health:
    ok: bool
    reasons: tuple[str, ...] = ()


def _utc(t: dt.datetime) -> dt.datetime:
    return t.astimezone(dt.timezone.utc)


def _ts_series(t: dt.datetime) -> pl.Series:
    return pl.Series("ts", [_utc(t)], dtype=pl.Datetime("us", "UTC"))


class FeedHealth:
    """Pure state machine: feed `on_message(msg, now)`, read `status(now)`. See module docstring."""

    def __init__(self, instruments: Iterable[str], profiles: Mapping[str, pl.DataFrame] | None = None, *,
                 gap_s: float = 20.0, stale_s: float = 60.0):
        self.instruments = list(instruments)
        self.profiles = dict(profiles or {})
        self.gap_s = gap_s
        self.stale_s = stale_s
        self._first_seen: dt.datetime | None = None
        self._last_msg: dt.datetime | None = None
        self._last_price: dict[str, tuple[Price, dt.datetime]] = {}  # instrument -> (price, arrival)

    def on_message(self, msg: Price | Heartbeat | None, now: dt.datetime) -> None:
        if msg is None:
            return
        if self._first_seen is None:
            self._first_seen = now
        self._last_msg = now
        if isinstance(msg, Price):
            self._last_price[msg.instrument] = (msg, now)

    def _in_session(self, now: dt.datetime) -> bool:
        return not _ts_series(now).to_frame().select(bars.off_session_expr())[0, 0]

    def _wide_spread(self, p: Price) -> str | None:
        prof = self.profiles.get(p.instrument)
        if prof is None:
            return None
        p99 = spreads.spread_at(_ts_series(p.ts), prof, "p99")[0]
        pips = p.spread / qa.pip_size(p.instrument)
        if p99 is not None and pips > p99:
            return f"spread:{p.instrument} {pips:.1f}>{p99:.1f}pips"
        return None

    def status(self, now: dt.datetime) -> Health:
        reasons: list[str] = []
        if self._last_msg is None or (now - self._last_msg).total_seconds() > self.gap_s:
            reasons.append("stream_gap")
        in_session = self._in_session(now)
        for inst in self.instruments:
            seen = self._last_price.get(inst)
            if seen is None:
                # never priced: stale once the stream has been up stale_s, if in session
                if in_session and self._first_seen is not None and (now - self._first_seen).total_seconds() > self.stale_s:
                    reasons.append(f"stale:{inst}")
                continue
            price, arrived = seen
            if not price.tradeable:
                reasons.append(f"not_tradeable:{inst}")
            elif in_session and (now - arrived).total_seconds() > self.stale_s:
                reasons.append(f"stale:{inst}")
            if (r := self._wide_spread(price)) and (now - arrived).total_seconds() <= self.stale_s:
                reasons.append(r)
        return Health(ok=not reasons, reasons=tuple(reasons))
