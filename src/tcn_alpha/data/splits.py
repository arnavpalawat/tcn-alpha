"""Data splits and the sealed-holdout guard (roadmap P0.8).

One split definition (development / validation / sealed holdout, UTC half-open ranges
[start, end)) and a guard that every loader must call. Sealed dates cannot be read
without an explicit, logged unseal token (docs/PLAN.md §5.3: holdout opened exactly once).

Usage contract for loaders
- Never read bars directly. Use `load_bars(...)`, or call
  `guard(range_or_df, purpose, instrument=..., token=...)` BEFORE reading and again on the
  frame you return. `guard` returns its input so it can wrap a return value.
- `purpose` is one of PURPOSES. "evaluation" is EURUSD-only; "pretrain" may also use
  GBPUSD / USDJPY (concept-layer pretraining only).
- Sealed access: `token = unseal("why", config)`; pass `token=` to the loader. Every
  unseal is logged (logger `tcn_alpha.splits`) and appended to `UNSEAL_LOG`.
- Intervals (labels with a horizon end) must be guarded on their END too: pass
  `time_cols=("t0", "t1")` so a label that reaches into sealed dates is blocked.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from tcn_alpha import config
from tcn_alpha.data import bars

log = logging.getLogger("tcn_alpha.splits")
UTC = dt.timezone.utc

PURPOSES = ("development", "validation", "evaluation", "pretrain", "holdout")
EVALUATION_INSTRUMENTS = frozenset({"EUR_USD", "EURUSD"})
PRETRAIN_INSTRUMENTS = EVALUATION_INSTRUMENTS | {"GBP_USD", "GBPUSD", "USD_JPY", "USDJPY"}


class HoldoutViolation(PermissionError):
    """Sealed dates, or a forbidden instrument/purpose, were requested without authority."""


def _utc(*a: int) -> dt.datetime:
    return dt.datetime(*a, tzinfo=UTC)


@dataclass(frozen=True)
class SplitConfig:
    """UTC half-open ranges. `sealed_end=None` means open-ended."""

    dev_start: dt.datetime
    dev_end: dt.datetime
    val_start: dt.datetime
    val_end: dt.datetime
    sealed_start: dt.datetime
    sealed_end: dt.datetime | None = None

    def __post_init__(self) -> None:
        pts = [self.dev_start, self.dev_end, self.val_start, self.val_end, self.sealed_start]
        if any(p.tzinfo is None for p in pts) or (self.sealed_end and self.sealed_end.tzinfo is None):
            raise ValueError("split bounds must be timezone-aware (UTC)")
        if not (self.dev_start < self.dev_end <= self.val_start < self.val_end <= self.sealed_start):
            raise ValueError("splits must be ordered and non-overlapping")
        if self.sealed_end is not None and self.sealed_end <= self.sealed_start:
            raise ValueError("sealed_end must follow sealed_start")

    def overlaps_sealed(self, start: dt.datetime, end: dt.datetime) -> bool:
        """True if the CLOSED range [start, end] touches the sealed range."""
        if end < self.sealed_start:
            return False
        return self.sealed_end is None or start < self.sealed_end


# Q2 decided by the user (brain d-cd2c, 2026-12-17): development 2010-2021 (purged WF-CV),
# validation 2022-2023, SEALED holdout 2024-2026, opened exactly once after Gate 4.
SPLIT = SplitConfig(
    dev_start=_utc(2010, 1, 1),
    dev_end=_utc(2022, 1, 1),  # development 2010-01-01 -> 2021-12-31
    val_start=_utc(2022, 1, 1),
    val_end=_utc(2024, 1, 1),  # validation 2022-01-01 -> 2023-12-31
    sealed_start=_utc(2024, 1, 1),  # sealed 2024-01-01 -> (open-ended)
)


@dataclass(frozen=True)
class UnsealToken:
    reason: str
    issued_at: dt.datetime
    config: SplitConfig


UNSEAL_LOG: list[UnsealToken] = []


def default_ledger_path() -> Path:
    return Path(config.data_dir()) / "holdout" / "unseal_ledger.jsonl"


def unseal(reason: str, split: SplitConfig = SPLIT, *, ledger: Path | None = None) -> UnsealToken:
    """Issue a logged token that permits reading sealed dates. Requires a written reason.

    The holdout may be opened exactly once (d-cd2c). For the real `SPLIT` every unseal is
    recorded in a persistent ledger (data_dir()/holdout/unseal_ledger.jsonl), and a second
    unseal of the same split raises HoldoutViolation. Other (test/synthetic) configs only use
    the ledger when one is passed explicitly.
    """
    if not reason or not reason.strip():
        raise ValueError("unseal requires a reason")
    if ledger is None and split == SPLIT:
        ledger = default_ledger_path()
    key = repr(split)
    if ledger is not None:
        ledger = Path(ledger)
        if ledger.exists():
            for line in ledger.read_text().splitlines():
                if line.strip() and json.loads(line).get("split") == key:
                    raise HoldoutViolation(
                        f"sealed holdout already opened for this split ({line.strip()}); it may be opened only once"
                    )
    tok = UnsealToken(reason.strip(), dt.datetime.now(UTC), split)
    if ledger is not None:
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with open(ledger, "a") as f:
            f.write(json.dumps({"split": key, "reason": tok.reason, "issued_at": tok.issued_at.isoformat()}) + "\n")
    UNSEAL_LOG.append(tok)
    log.warning("SEALED HOLDOUT UNSEALED: %s (at %s)", tok.reason, tok.issued_at.isoformat())
    return tok


def check_instrument(instrument: str | None, purpose: str) -> None:
    if purpose not in PURPOSES:
        raise HoldoutViolation(f"unknown purpose {purpose!r}; expected one of {PURPOSES}")
    if instrument is None:
        if purpose in ("evaluation", "holdout"):
            raise HoldoutViolation(f"purpose {purpose!r} requires an explicit instrument")
        return
    allowed = PRETRAIN_INSTRUMENTS if purpose == "pretrain" else EVALUATION_INSTRUMENTS
    if purpose in ("development", "validation") and instrument not in EVALUATION_INSTRUMENTS:
        raise HoldoutViolation(f"{instrument} not allowed for {purpose}: EURUSD only (pretrain may use others)")
    if instrument not in allowed:
        raise HoldoutViolation(f"{instrument} not allowed for purpose {purpose!r}")


def guard(
    data,
    purpose: str,
    *,
    instrument: str | None = None,
    token: UnsealToken | None = None,
    split: SplitConfig = SPLIT,
    time_cols: tuple[str, ...] = ("ts_close",),
):
    """Raise HoldoutViolation unless `data` may be read for `purpose`; return `data` unchanged.

    `data` is a polars DataFrame (checked over `time_cols`; the max of every column and the min
    of the first are used) or a (start, end) tuple of tz-aware datetimes (closed range).

    Purpose ranges: development must lie inside [dev_start, dev_end), validation inside
    [val_start, val_end) (a token does not widen either); pretrain/evaluation only avoid the sealed
    range; holdout must touch it and needs the token.
    """
    check_instrument(instrument, purpose)
    if isinstance(data, pl.DataFrame):
        if data.height == 0:
            return data
        start = data[time_cols[0]].min()
        end = max(data[c].max() for c in time_cols)
    else:
        start, end = data
    if start.tzinfo is None or end.tzinfo is None:
        raise HoldoutViolation("range bounds must be timezone-aware (UTC)")
    if purpose in ("development", "validation"):
        lo, hi = (split.dev_start, split.dev_end) if purpose == "development" else (split.val_start, split.val_end)
        if start < lo or end >= hi:  # closed [start, end] must sit inside the half-open [lo, hi)
            raise HoldoutViolation(
                f"range {start.isoformat()}..{end.isoformat()} is outside the {purpose} split "
                f"[{lo.isoformat()}, {hi.isoformat()}); use the purpose that owns those dates"
            )
    if split.overlaps_sealed(start, end):
        if token is None or token.config != split:
            raise HoldoutViolation(
                f"range {start.isoformat()}..{end.isoformat()} touches sealed holdout "
                f"(>= {split.sealed_start.isoformat()}); an unseal token is required"
            )
        log.warning("sealed read by token %r for purpose %s", token.reason, purpose)
    elif purpose == "holdout":
        raise HoldoutViolation("purpose 'holdout' must request sealed dates")
    return data


def _file_year(t: dt.datetime) -> int:
    """Year file that holds a bar closing at t (files hold [Y-01-01, (Y+1)-01-01), bars.build_year)."""
    return t.year


def _read_year(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path)


def load_bars(
    instrument: str,
    tf: str,
    start: dt.datetime,
    end: dt.datetime | None,
    purpose: str,
    *,
    token: UnsealToken | None = None,
    split: SplitConfig = SPLIT,
    root: Path | None = None,
) -> pl.DataFrame:
    """Guarded bars loader: rows with start <= ts_close < end (end=None -> up to the sealed boundary
    unless a token is held). The guard runs on the REQUEST before any file is opened, and again on
    the result.

    File rule (bars.build_year): year file Y holds bars with Y-01-01 <= ts_close < (Y+1)-01-01, so the
    files opened are exactly start.year .. (end - 1us).year. A window ending at a sealed boundary never
    opens a file containing sealed rows."""
    root = root or config.data_dir()
    if end is None:
        end = split.sealed_start if token is None else (split.sealed_end or _utc(2100, 1, 1))
    one_us = dt.timedelta(microseconds=1)
    guard((start, end - one_us), purpose, instrument=instrument, token=token, split=split)
    frames = []
    for year in range(_file_year(start), _file_year(end - one_us) + 1):
        p = bars.bars_path(root, instrument, tf, year)
        if p.exists():
            frames.append(_read_year(p))
    if not frames:
        return pl.DataFrame(schema={"ts_close": pl.Datetime("us", "UTC")})
    df = pl.concat(frames).filter((pl.col("ts_close") >= start) & (pl.col("ts_close") < end)).sort("ts_close")
    return guard(df, purpose, instrument=instrument, token=token, split=split)
