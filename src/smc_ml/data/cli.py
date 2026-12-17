"""smc-data: phase 0 data pipeline CLI.

  smc-data download --start 2010-01-01 [--end YYYY-MM-DD] [--instruments EUR_USD,...]
  smc-data build    --start 2010-01-01 [--end ...]      raw -> monthly candle parquet
Dates are UTC; --end is exclusive and defaults to today (only closed days are fetched).
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import time

from smc_ml.config import OandaSettings, data_dir

DEFAULT_INSTRUMENTS = "EUR_USD,GBP_USD,USD_JPY"


def _date(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


def _months(start: dt.date, end: dt.date):
    y, m = start.year, start.month
    while dt.date(y, m, 1) < end:
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def log(msg: str) -> None:
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def cmd_download(args) -> int:
    from smc_ml.data import raw
    from smc_ml.data.oanda import OandaClient

    client = OandaClient(OandaSettings.load(), max_rps=args.rps)
    root = data_dir()
    for inst in args.instruments.split(","):
        for y, m in _months(args.start, args.end):
            t0, fetched, skipped, n = time.monotonic(), 0, 0, 0
            first = max(args.start, dt.date(y, m, 1))
            last = min(args.end, dt.date(y + m // 12, m % 12 + 1, 1))
            for day in raw.iter_days(first, last):
                r = raw.download_day(client, root, inst, args.gran, day)
                skipped += r.skipped
                fetched += not r.skipped
                n += r.candles
            log(f"{inst} {args.gran} {y:04d}-{m:02d}: {fetched} days fetched, {skipped} already stored, "
                f"{n} candles, {time.monotonic() - t0:.0f}s")
    return 0


def cmd_build(args) -> int:
    from smc_ml.data import candles

    root = data_dir()
    for inst in args.instruments.split(","):
        for y, m in _months(args.start, args.end):
            df, manifest = candles.build_month(root, inst, args.gran, y, m)
            log(f"{inst} {y:04d}-{m:02d}: {df.height} candles, {len(manifest['missing_raw_days'])} raw days missing")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="smc-data", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--start", type=_date, required=True)
        sp.add_argument("--end", type=_date, default=dt.datetime.now(dt.timezone.utc).date())
        sp.add_argument("--instruments", default=DEFAULT_INSTRUMENTS)
        sp.add_argument("--gran", default="S5")

    d = sub.add_parser("download", help="fetch raw OANDA candles (resumable)")
    common(d)
    d.add_argument("--rps", type=float, default=8.0, help="max requests per second")
    d.set_defaults(fn=cmd_download)

    b = sub.add_parser("build", help="decode raw days into monthly parquet")
    common(b)
    b.set_defaults(fn=cmd_build)

    args = p.parse_args(argv)
    if args.end <= args.start:
        p.error("--end must be after --start")
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
