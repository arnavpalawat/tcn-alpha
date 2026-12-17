"""Raw layer: OANDA responses stored exactly as received, one file per UTC day.

data/raw/oanda/<INSTRUMENT>/<GRAN>/<YYYY>/<YYYY-MM-DD>.json.gz   responses for the day
data/raw/oanda/<INSTRUMENT>/<GRAN>/<YYYY>/<YYYY-MM-DD>.meta.json sha256 + counts, written last

A day is complete iff its .meta.json exists (both files are written atomically,
data first). Raw files are never edited; fixes happen in later layers.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

from tcn_alpha.data.oanda import MAX_CANDLES_PER_REQUEST, OandaClient

SCHEMA_VERSION = 1
GRANULARITY_SECONDS = {"S5": 5, "S10": 10, "S15": 15, "S30": 30, "M1": 60, "M5": 300, "M15": 900}
DAY = 86_400


def window_seconds(granularity: str) -> int:
    """Largest divisor of a day whose window stays under the per-request candle cap."""
    g = GRANULARITY_SECONDS[granularity]
    for hours in (24, 12, 8, 6, 4, 3, 2, 1):
        if hours * 3600 // g <= MAX_CANDLES_PER_REQUEST:
            return hours * 3600
    raise ValueError(granularity)


def day_paths(root: Path, instrument: str, granularity: str, day: dt.date) -> tuple[Path, Path]:
    d = root / "raw" / "oanda" / instrument / granularity / f"{day.year:04d}"
    return d / f"{day.isoformat()}.json.gz", d / f"{day.isoformat()}.meta.json"


def day_start_epoch(day: dt.date) -> int:
    return int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp())


def iter_days(start: dt.date, end: dt.date) -> Iterator[dt.date]:
    """[start, end) by calendar day."""
    d = start
    while d < end:
        yield d
        d += dt.timedelta(days=1)


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


@dataclass
class DayResult:
    day: dt.date
    candles: int
    skipped: bool


def download_day(client: OandaClient, root: Path, instrument: str, granularity: str, day: dt.date,
                 now: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.timezone.utc)) -> DayResult:
    data_path, meta_path = day_paths(root, instrument, granularity, day)
    if meta_path.exists():
        return DayResult(day, json.loads(meta_path.read_text())["candles"], skipped=True)
    start = day_start_epoch(day)
    if start + DAY > now().timestamp():
        raise ValueError(f"{day} has not closed yet; only completed UTC days are stored")
    step = window_seconds(granularity)
    windows, total = [], 0
    for w_start in range(start, start + DAY, step):
        r = client.fetch_candles(instrument, granularity, w_start, w_start + step)
        payload = json.loads(r.body)  # raises on non-JSON: never store garbage silently
        if payload.get("instrument") != instrument or payload.get("granularity") != granularity:
            raise ValueError(f"response does not match request {r.url}")
        total += len(payload.get("candles", []))
        windows.append({"from": w_start, "to": w_start + step, "url": r.url, "status": r.status,
                        "attempts": r.attempts, "body": r.body.decode("utf-8")})
    doc = {"schema": SCHEMA_VERSION, "source": "oanda-v20", "instrument": instrument,
           "granularity": granularity, "price": "BA", "day": day.isoformat(), "windows": windows}
    blob = gzip.compress(json.dumps(doc).encode(), mtime=0)
    _atomic_write(data_path, blob)
    meta = {"schema": SCHEMA_VERSION, "file": data_path.name, "sha256": hashlib.sha256(blob).hexdigest(),
            "bytes": len(blob), "candles": total, "windows": len(windows),
            "fetched_at": now().isoformat(timespec="seconds")}
    _atomic_write(meta_path, json.dumps(meta, indent=1).encode())
    return DayResult(day, total, skipped=False)


def read_day(root: Path, instrument: str, granularity: str, day: dt.date, verify: bool = True) -> dict | None:
    """Return the stored day document, or None if the day was never completed."""
    data_path, meta_path = day_paths(root, instrument, granularity, day)
    if not meta_path.exists():
        return None
    blob = data_path.read_bytes()
    if verify:
        meta = json.loads(meta_path.read_text())
        if hashlib.sha256(blob).hexdigest() != meta["sha256"]:
            raise ValueError(f"hash mismatch for {data_path}")
    return json.loads(gzip.decompress(blob))
