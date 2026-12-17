"""python -m tcn_alpha.viz --tf M15 --start 2010-03-01 --end 2010-03-03 --out chart.html [--events ev.parquet] [--state-updates up.parquet]

Bars come from data/bars/oanda/<INSTRUMENT>/<TF>/<YYYY>.parquet (or --bars FILE) via the holdout guard
(--purpose development|validation; sealed 2024+ is refused). Dates are UTC.
Killzone shading: --sessions "London KZ=02:00-05:00" (NY clock; repeatable). No default table (D7 open).
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import polars as pl

from tcn_alpha.data import splits
from tcn_alpha.viz.chart import render
from tcn_alpha.viz.events import to_utc
from tcn_alpha.viz.sessions import Window


PURPOSES = ("development", "validation")  # never holdout: viz has no unseal path


def load_bars(args, t0, t1) -> pl.DataFrame:
    """Bars for the inclusive window [t0, t1], always through the holdout guard (purpose from --purpose)."""
    if args.bars:
        return splits.guard(pl.read_parquet(args.bars), args.purpose, instrument=args.instrument)
    end = t1 + dt.timedelta(microseconds=1)
    df = splits.load_bars(args.instrument, args.tf, t0, end, args.purpose)
    if df.height == 0:
        raise SystemExit(f"no bars found for {args.instrument} {args.tf} {t0.isoformat()}..{t1.isoformat()} under {splits.config.data_dir()}")
    return df


def parse_window(s: str, tz: str) -> Window:
    name, _, span = s.rpartition("=")
    start, _, end = span.partition("-")
    if not name or not end:
        raise SystemExit(f"bad --sessions {s!r}; expected NAME=HH:MM-HH:MM")
    return Window(name, start, end, tz)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tcn_alpha.viz", description=__doc__.splitlines()[0])
    p.add_argument("--tf", required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True, help="inclusive instant (UTC)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--instrument", default="EUR_USD")
    p.add_argument("--purpose", choices=PURPOSES, default="development",
                   help="split the window must lie in: development 2010-2021 (default) or validation 2022-2023; sealed dates are refused")
    p.add_argument("--bars", type=Path, help="bars parquet file instead of the data directory")
    p.add_argument("--events", type=Path, help="events parquet with the spec section 1 columns")
    p.add_argument("--state-updates", type=Path, help="state_updates parquet (event_id, known_at, changes) from run_detector")
    p.add_argument("--sessions", action="append", default=[], metavar="NAME=HH:MM-HH:MM")
    p.add_argument("--session-tz", default="America/New_York")
    p.add_argument("--no-anchor", action="store_true", help="hide the anchor_at connectors")
    p.add_argument("--spread", action="store_true", help="add a spread subplot")
    p.add_argument("--band", action="store_true", help="draw the bid/ask close band")
    a = p.parse_args(argv)
    t0, t1 = to_utc(a.start), to_utc(a.end)
    try:
        bars = load_bars(a, t0, t1)
    except splits.HoldoutViolation as e:
        raise SystemExit(f"refused: {e}")
    events = pl.read_parquet(a.events) if a.events else None
    updates = pl.read_parquet(a.state_updates) if a.state_updates else None
    out = render(bars, events, t0, t1, a.tf, a.out, show_anchor=not a.no_anchor,
                 show_spread=a.spread, state_updates=updates, show_band=a.band,
                 sessions=[parse_window(s, a.session_tz) for s in a.sessions])
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
