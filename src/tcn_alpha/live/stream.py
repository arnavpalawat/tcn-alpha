"""L.1 live market data path: OANDA candles -> the SAME bar builder -> the SAME incremental detectors.

Invariant (PLAN §3, roadmap L.1): live bars and detector output are identical to the backtest's on the same
data. That is guaranteed by construction, not re-implementation:

- Source: completed S5 bid/ask candles polled from OANDA's REST candles endpoint (`CandlePoller`), decoded by
  `candles.decode_day` -- the exact source and decoder of the historical download. The pricing stream
  (live/feed.py) is NOT used to build bars: it is throttled/conflated, so stream-built candles would differ
  from history. It serves executable prices and feed health instead.
- Bars: `BarBuilder` buffers in-session candles per bucket and, when a bucket is complete, builds its bar with
  `bars.make_bars` on exactly that bucket's candles -- the batch function, applied to the same rows.
- Detectors: `LiveEngine` instantiates `smc.suite.DETECTORS` factories and feeds each completed bar to
  `Detector.update`, the same call `run_detector` makes in batch.

Completeness: a bucket closing at C is final once candles are known complete up to C (the poll watermark).
A candle arriving for an already-finalized bucket is a hard error (`LateCandleError`): it would make live
differ from history, so the caller must halt rather than continue silently.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import polars as pl

from tcn_alpha.data import bars as bars_mod
from tcn_alpha.data import candles
from tcn_alpha.data.oanda import OandaClient
from tcn_alpha.smc.core import Detector, Step

UTC = dt.timezone.utc
S5 = dt.timedelta(seconds=5)


class LateCandleError(RuntimeError):
    """A candle arrived for a bucket that was already finalized: live would diverge from the backtest."""


class BarBuilder:
    """Completed bars for one timeframe from an ordered stream of S5 candles (candles schema)."""

    def __init__(self, tf: str) -> None:
        self.tf = tf
        self._buf: list[pl.DataFrame] = []
        self._open_close: dt.datetime | None = None  # ts_close of the bucket being filled
        self._last_final: dt.datetime | None = None  # ts_close of the last finalized bucket
        self._last_ts: dt.datetime | None = None  # last candle ts accepted

    def _finalize(self) -> list[dict[str, Any]]:
        if self._open_close is None:
            return []
        rows = pl.concat(self._buf)
        built = bars_mod.make_bars(rows, self.tf)  # the batch builder on exactly this bucket's candles
        self._last_final, self._open_close, self._buf = self._open_close, None, []
        if built.height > 1:
            raise AssertionError(f"{self.tf}: one bucket produced {built.height} bars")
        return list(built.iter_rows(named=True))

    def add(self, new: pl.DataFrame) -> list[dict[str, Any]]:
        """Accept candles (strictly after everything seen). Returns bars completed by bucket change."""
        if new.height == 0:
            return []
        new = new.sort("ts")
        first = new["ts"][0]
        if self._last_ts is not None and first <= self._last_ts:
            raise ValueError(f"{self.tf}: candles must be strictly increasing ({first} <= {self._last_ts})")
        self._last_ts = new["ts"][-1]
        new = new.filter(~bars_mod.off_session_expr())  # make_bars drops them too; keeps buckets monotone
        if new.height == 0:
            return []
        keyed = bars_mod.bucket(new, self.tf).drop("ts_open")
        out: list[dict[str, Any]] = []
        for (close,), part in keyed.group_by("ts_close", maintain_order=True):
            if self._last_final is not None and close <= self._last_final:
                raise LateCandleError(f"{self.tf}: candle for bucket {close} after it was finalized")
            if self._open_close is not None and close != self._open_close:
                out += self._finalize()
            self._open_close = close
            self._buf.append(part.drop("ts_close"))
        return out

    def advance(self, watermark: dt.datetime) -> list[dict[str, Any]]:
        """Candles are known complete up to `watermark` (exclusive): finalize the open bucket if it has closed."""
        if self._open_close is not None and self._open_close <= watermark:
            return self._finalize()
        return []


@dataclass
class LiveBar:
    tf: str
    bar: Mapping[str, Any]
    steps: dict[str, Step] = field(default_factory=dict)


class LiveEngine:
    """Bars + detector steps for several timeframes from one instrument's S5 candles."""

    def __init__(self, tfs: Sequence[str], detectors: Mapping[str, Callable[[str], Detector]] | None = None,
                 names: Sequence[str] | None = None) -> None:
        if detectors is None:
            from tcn_alpha.smc.suite import DETECTORS as detectors  # the same registry the batch suite runs
        names = list(names or detectors)
        self.tfs = list(tfs)
        self.builders = {tf: BarBuilder(tf) for tf in self.tfs}
        self.detectors = {tf: {n: detectors[n](tf) for n in names} for tf in self.tfs}

    def ingest(self, new: pl.DataFrame, watermark: dt.datetime) -> list[LiveBar]:
        """Feed newly completed candles and the completeness watermark; returns finished bars in time order."""
        out: list[LiveBar] = []
        for tf in self.tfs:
            b = self.builders[tf]
            for bar in b.add(new) + b.advance(watermark):
                out.append(LiveBar(tf, bar, {n: d.update(bar) for n, d in self.detectors[tf].items()}))
        order = {tf: i for i, tf in enumerate(self.tfs)}
        return sorted(out, key=lambda lb: (lb.bar["ts_close"], order[lb.tf]))


class CandlePoller:
    """Polls OANDA for COMPLETED S5 candles after the last one delivered (same endpoint and decoder as history).

    `grace` keeps the watermark behind wall-clock time so a candle that completes but is published a few seconds
    late is still fetched before its bucket is finalized (a late one raises LateCandleError downstream)."""

    def __init__(self, client: OandaClient, instrument: str, start: dt.datetime, granularity: str = "S5",
                 grace: dt.timedelta = dt.timedelta(seconds=15), clock: Callable[[], dt.datetime] = lambda: dt.datetime.now(UTC)):
        self.client, self.instrument, self.granularity, self.grace, self.clock = client, instrument, granularity, grace, clock
        self.cursor = start  # candles with ts >= cursor not yet delivered
        self.max_window = dt.timedelta(hours=6)  # <= 5000 S5 candles per request

    def poll(self) -> tuple[pl.DataFrame, dt.datetime]:
        """Returns (new complete candles, watermark). Candles cover [old cursor, watermark)."""
        now = self.clock() - self.grace
        end = now - dt.timedelta(seconds=now.second % 5, microseconds=now.microsecond)  # 5 s grid
        frames = []
        while self.cursor < end:
            stop = min(end, self.cursor + self.max_window)
            lo, hi = int(self.cursor.timestamp()), int(stop.timestamp())
            r = self.client.fetch_candles(self.instrument, self.granularity, lo, hi)
            frames.append(candles.decode_day({"windows": [{"from": lo, "to": hi, "body": r.body.decode("utf-8")}]}))
            self.cursor = stop
        df = pl.concat(frames) if frames else candles.with_flags(pl.DataFrame(schema=candles.SCHEMA))
        return df, max(end, self.cursor)


def run(engine: LiveEngine, poller: CandlePoller, on_bar: Callable[[LiveBar], None], interval_s: float = 5.0,
        sleep: Callable[[float], None] = time.sleep, max_polls: int | None = None) -> None:
    """Poll forever (or `max_polls` times), pushing every completed bar through `on_bar`."""
    n = 0
    while max_polls is None or n < max_polls:
        new, watermark = poller.poll()
        for lb in engine.ingest(new, watermark):
            on_bar(lb)
        n += 1
        sleep(interval_s)


def bar_record(lb: LiveBar) -> str:
    """One JSON line per bar for logs (events summarized), stable keys."""
    evs = {n: [e.type for e in s.events] for n, s in lb.steps.items() if s.events}
    return json.dumps({"tf": lb.tf, "ts_close": lb.bar["ts_close"].isoformat(), "mid_c": lb.bar["mid_c"], "events": evs}, sort_keys=True)
