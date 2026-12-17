"""tcn-data: phase 0 data pipeline CLI.

  tcn-data download --start 2010-01-01 [--end YYYY-MM-DD] [--instruments EUR_USD,...]
  tcn-data build    --start 2010-01-01 [--end ...]      raw -> monthly candle parquet
  tcn-data bars     --start 2010-01-01 [--end ...]      candles -> M1..W bars, per year
  tcn-data qa       --start 2010-01-01 [--end ...]      QA report -> data/qa/
Dates are UTC; --end is exclusive and defaults to today (only closed days are fetched).
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import time

from tcn_alpha.config import OandaSettings, data_dir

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
    from tcn_alpha.data import raw
    from tcn_alpha.data.oanda import OandaClient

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
    from tcn_alpha.data import candles

    root = data_dir()
    for inst in args.instruments.split(","):
        for y, m in _months(args.start, args.end):
            df, manifest = candles.build_month(root, inst, args.gran, y, m)
            log(f"{inst} {y:04d}-{m:02d}: {df.height} candles, {len(manifest['missing_raw_days'])} raw days missing")
    return 0


def _years(args) -> list[int]:
    return list(range(args.start.year, (args.end - dt.timedelta(days=1)).year + 1))


def cmd_bars(args) -> int:
    from tcn_alpha.data import bars

    for inst in args.instruments.split(","):
        for year in _years(args):
            log(f"{inst} {year} bars: {bars.build_year(data_dir(), inst, year, args.gran)}")
    return 0


def cmd_qa(args) -> int:
    from tcn_alpha.data import qa_report

    for inst in args.instruments.split(","):
        summ = qa_report.run(data_dir(), inst, _years(args), args.gran)
        log(f"{inst}: QA over {summ.height} years -> {data_dir() / 'qa' / f'{inst}_{args.gran}.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tcn-data", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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

    for name, fn, text in (("bars", cmd_bars, "build M1..W bars per year"), ("qa", cmd_qa, "write QA report")):
        sp = sub.add_parser(name, help=text)
        common(sp)
        sp.set_defaults(fn=fn)

    args = p.parse_args(argv)
    if args.end <= args.start:
        p.error("--end must be after --start")
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
