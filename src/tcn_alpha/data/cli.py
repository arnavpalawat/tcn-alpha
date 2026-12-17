"""tcn-data: phase 0 data pipeline CLI.

  tcn-data download --start 2010-01-01 [--end YYYY-MM-DD] [--instruments EUR_USD,...]
  tcn-data build    --start 2010-01-01 [--end ...]      raw -> monthly candle parquet
  tcn-data bars     --start 2010-01-01 [--end ...]      candles -> M1..W bars, per year
  tcn-data qa       --start 2010-01-01 [--end ...]      QA report -> data/qa/
  tcn-data spreads  --start 2010-01-01                 spread profile (development years) -> data/spreads/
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
    if "EUR_USD" in args.instruments.split(","):
        n = qa_report.news_check(data_dir(), "EUR_USD", args.gran).height
        log(f"news schedule check over {n} events -> {data_dir() / 'qa' / 'news_EUR_USD.md'}")
    return 0


def _crosscheck_hours(args) -> list[dt.datetime]:
    from tcn_alpha.data import crosscheck

    weeks = crosscheck.sample_weeks(range(args.start.year, args.end.year + 1), until=args.end)
    # Tuesday and Thursday of each seeded week: small enough to respect Dukascopy's throttling
    days = [w + dt.timedelta(days=i) for w in weeks for i in (1, 3)] + [dt.date.fromisoformat(d) for d in args.extra_days]
    return [dt.datetime(d.year, d.month, d.day, h, tzinfo=dt.timezone.utc) for d in sorted(set(days)) for h in range(24)]


def cmd_duka(args) -> int:
    from tcn_alpha.data import dukascopy

    hours = _crosscheck_hours(args)
    log(f"Dukascopy {args.symbol}: {len(hours)} hours requested at {args.rps}/s")
    log(f"Dukascopy {args.symbol}: {dukascopy.download_hours(data_dir(), args.symbol, hours, rps=args.rps)}")
    return 0


def cmd_spreads(args) -> int:
    """Spread profile per instrument over the DEVELOPMENT years only (splits.SPLIT dev range)."""
    from tcn_alpha.data import spreads

    for inst in args.instruments.split(","):
        prof = spreads.build_profile(data_dir(), inst)
        day = prof.filter(prof["regime"] != "mixed")
        log(f"{inst} spread profile: {prof.height} (regime, minute) rows; median of medians "
            f"{day['median'].median()} pips, worst minute p99 {day['p99'].max()} pips")
    return 0


def _sealed_cutoff(d: dt.date) -> dt.date:
    from tcn_alpha.data import splits

    return min(d, splits.SPLIT.sealed_start.date())  # never analyse sealed holdout years (d-cd2c)


def cmd_fxcm(args) -> int:
    from tcn_alpha.data import fxcm

    weeks = fxcm.sample_weeks(range(args.start.year, _sealed_cutoff(args.end).year))
    log(f"FXCM {args.symbol}: {len(weeks)} weeks {weeks}")
    log(f"FXCM {args.symbol}: {fxcm.download(data_dir(), args.symbol, weeks)}")
    return 0


def _reference_chunks(args, root):
    """Yield reference M1 frames (ts_close, mid_c), one per downloaded file/day, before the sealed cutoff."""
    import polars as pl

    from tcn_alpha.data import dukascopy, fxcm

    cutoff = dt.datetime.combine(_sealed_cutoff(args.end), dt.time(), dt.timezone.utc)
    if args.source == "fxcm":
        for year, week in fxcm.sample_weeks(range(args.start.year, cutoff.year)):
            p = root / "external" / "fxcm" / "m1" / fxcm.rel_path(args.symbol, year, week)
            if p.exists():
                yield fxcm.parse(p.read_bytes()).filter(pl.col("ts_close") <= cutoff)
        return
    by_day: dict[dt.date, list] = {}
    for h in _crosscheck_hours(args):
        p = root / "external" / "dukascopy" / dukascopy.rel_path(args.symbol, h)
        if h < cutoff and p.exists():
            by_day.setdefault(h.date(), []).append(dukascopy.decode(p.read_bytes(), args.symbol, h))
    for day in sorted(by_day):
        yield dukascopy.to_m1(pl.concat(by_day[day]))


def cmd_crosscheck(args) -> int:
    import polars as pl

    from tcn_alpha.data import bars, candles, crosscheck, qa

    root, inst = data_dir(), args.instruments.split(",")[0]
    ours_parts, ref_parts = [], []
    for ref in _reference_chunks(args, root):
        if ref.height == 0:
            continue
        lo = ref["ts_close"].min().date() - dt.timedelta(days=1)
        hi = ref["ts_close"].max().date() + dt.timedelta(days=1)
        m1 = bars.make_bars(candles.load(root, inst, args.gran, lo, hi), "M1")
        ours_parts.append(m1.filter(pl.col("ts_close").is_in(ref["ts_close"])).select("ts_close", "mid_c"))
        ref_parts.append(ref.select("ts_close", "mid_c"))
    if not ref_parts:
        log(f"crosscheck: no {args.source} reference files found; run `tcn-data {'fxcm' if args.source == 'fxcm' else 'duka'}` first")
        return 1
    ours, ref = pl.concat(ours_parts).unique("ts_close"), pl.concat(ref_parts).unique("ts_close")
    pip = qa.pip_size(inst)
    summary, per_day = crosscheck.compare(ours, ref, pip)
    shift, scores = crosscheck.best_shift(ours, ref, pip)
    per_year = (ours.join(ref, on="ts_close", suffix="_ref")
                .with_columns(((pl.col("mid_c") - pl.col("mid_c_ref")) / pip).alias("d"))
                .group_by(pl.col("ts_close").dt.year().alias("year"))
                .agg(pl.len().alias("minutes"), pl.col("d").median().round(2).alias("median_diff"),
                     pl.col("d").abs().mean().round(2).alias("mean_abs_diff")).sort("year"))
    out = root / "qa"
    out.mkdir(parents=True, exist_ok=True)
    per_day.write_parquet(out / f"crosscheck_{inst}_{args.source}_days.parquet")
    lines = [f"# Cross-check — OANDA {inst} vs {args.source} {args.symbol} (M1 mid close)", "",
             f"Seeded random sample, development + validation years only (sealed holdout excluded, d-cd2c); "
             f"{ref.height} reference minutes, {summary['matched_minutes']} matched.", "",
             f"**Clock alignment:** best shift {shift:+d} min (0 = clocks agree). Mean |diff| pips by shift: "
             + ", ".join(f"{k:+d}: {v:.2f}" for k, v in scores.items() if v is not None), "", "## Summary", ""]
    lines += [f"- {k}: {v}" for k, v in summary.items()]
    lines += ["", "## By year (pips, OANDA minus reference)", "", "| year | minutes | median_diff | mean_abs_diff |", "|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |" for r in per_year.rows()]
    lines += ["", "## Worst days", "", "| date | minutes | mean_abs_diff | minutes_over_threshold |", "|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]} | {r[2]:.2f} | {r[3]} |" for r in per_day.head(15).rows()]
    (out / f"crosscheck_{inst}_{args.source}.md").write_text("\n".join(lines) + "\n")
    log(f"crosscheck {inst} vs {args.source}: shift {shift:+d}, {summary}")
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

    for name, fn, text in (("bars", cmd_bars, "build M1..W bars per year"), ("qa", cmd_qa, "write QA report"),
                           ("spreads", cmd_spreads, "spread profile by UTC minute and DST regime (dev years)")):
        sp = sub.add_parser(name, help=text)
        common(sp)
        sp.set_defaults(fn=fn)

    for name, fn, text in (("duka", cmd_duka, "download Dukascopy sample for cross-checks"),
                           ("fxcm", cmd_fxcm, "download FXCM M1 sample for cross-checks"),
                           ("crosscheck", cmd_crosscheck, "compare OANDA M1 against a reference sample")):
        sp = sub.add_parser(name, help=text)
        common(sp)
        sp.add_argument("--symbol", default="EURUSD")
        sp.add_argument("--extra-days", nargs="*", default=["2010-12-09", "2010-07-12", "2010-10-07"])
        sp.add_argument("--rps", type=float, default=0.2)
        sp.add_argument("--source", choices=["fxcm", "dukascopy"], default="fxcm")
        sp.set_defaults(fn=fn)

    args = p.parse_args(argv)
    if args.end <= args.start:
        p.error("--end must be after --start")
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
