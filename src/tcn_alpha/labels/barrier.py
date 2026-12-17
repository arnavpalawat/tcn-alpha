"""Triple-barrier outcome labels with S5 tie resolution (roadmap P2.4; docs/smc-spec.md §1, §5, §7).

LABELS ARE TARGETS ONLY. They look forward by design and must never be joined into features.
The only causal requirement is on the interval: entry happens strictly after `known_at`.

Label definition (one row per candidate; candidate columns pass through untouched)
- Entry: the first bar of the candidate's `tf` whose `ts_open >= known_at` (t+1). Long fills at that
  bar's ASK open plus entry slippage; short at its BID open minus entry slippage. Never at `known_at`.
- Barriers are the candidate's ABSOLUTE price levels `sl` / `tp` (structural; same as the P2.2 backtester),
  not re-based on the fill. 1R = |entry_fill - sl|, so entry slippage changes R on every outcome.
  If the fill is already at or beyond SL or TP, the row is not labelled: label 0, null ret_R/ret_pips,
  exit_reason "entry_beyond_barrier", censored False (t0 = t1 = entry bar close, bars_held 0).
- Entry bar: a market entry fills at the bar's open, so that bar's full range comes after the fill and
  both barriers are checked on it, with the normal S5 tie rules.
- Executable side for exits: a long's SL/TP are tested on BID high/low, a short's on ASK low/high.
- Vertical barrier: the bar `horizon` bars after entry (entry bar = bar 1), or, if `max_wallclock` is
  given and sooner, the first bar with ts_close >= ts_open(entry) + max_wallclock (may overshoot by up
  to one bar). The exit is decided at that bar's close and FILLS at the next available bar's executable
  open (long on bid, short on ask, slippage "market"), as the P2.2 engine fills a market close, so
  weekend gaps agree. t1 = the fill bar's ts_close. With no next visible bar (data end / sealed) the row
  is censored; a close is never used as a fill.
- Ties: if SL and TP are both touched inside one entry-TF bar, scan the S5 candles of that bar in
  time order. First candle touching decides (`tie_rule` "s5"); both inside one S5 candle ->
  stop first ("s5_same_candle_stop_first"); no S5 for that bar -> stop first ("no_s5_stop_first").
  Otherwise "none".
- Gaps: if a bar's (or S5 candle's) executable OPEN is already through a barrier, the exit is at that
  open, not at the barrier level (worse for a stop, better for a take-profit).
- Label: +1 TP first, -1 SL first, 0 time barrier (and 0 for censored rows, see below).
- ret_R / ret_pips are net of entry+exit slippage, the spread (bid vs ask sides) and 2 commissions;
  R = pnl / |entry_fill - sl|.
- mfe_R / mae_R: best / worst excursion (R, mae >= 0) on the executable side while held. On a barrier
  exit bar only the exit price counts (intra-bar order unknown); a time-exit fill bar contributes only its open (the exit price).
- Censoring: if no barrier is hit and the time exit cannot fill inside the visible data, the row is
  flagged `censored=True` with exit at the last visible bar (`exit_reason` "censored_data_end" or
  "censored_sealed"), label 0, ret_R/ret_pips null. Visible data ends before `split.sealed_start`
  unless a matching unseal token is passed (bars with ts_close >= sealed_start are invisible, so
  t1 < sealed_start). A candidate with no visible entry bar is censored with null t0/t1/prices.
  Filter censored rows before CV; they are never dropped here.
- Interval for purging (cv.py): t0 = ts_close of the entry bar (> known_at always; matches cv.py's
  contract and the average_uniqueness grid of bar closes), t1 = ts_close of the exit bar (conservative:
  >= the true exit instant). `entry_ts` is the actual fill time (entry bar open, == known_at normally).

Cost interface (duck-typed; matches P2.1 `CostModel`): `slippage(ts, side, kind) -> float` with side +1
(buy) / -1 (sell) and kind in market|stop|limit returns a NON-NEGATIVE price magnitude, applied as
`fill = quote + side*slip`. Mapping (as the backtester): entry at open "market"; SL exit "stop"; TP exit
"limit"; time exit at the next bar's open "market". `commission(units)` is account currency per fill, charged on entry
and exit (price-equivalent commission/units).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import polars as pl

from tcn_alpha.data import splits

EXIT_REASONS = ("tp", "sl", "time", "censored_data_end", "censored_sealed")
TIE_RULES = ("none", "s5", "s5_same_candle_stop_first", "no_s5_stop_first")
REQUIRED = ("candidate_id", "known_at", "tf", "direction", "entry_ref", "sl", "tp")
OUT_SCHEMA = {
    "label": pl.Int64, "ret_R": pl.Float64, "ret_pips": pl.Float64,
    "t0": pl.Datetime("us", "UTC"), "t1": pl.Datetime("us", "UTC"), "entry_ts": pl.Datetime("us", "UTC"),
    "entry_price": pl.Float64, "exit_price": pl.Float64,
    "exit_reason": pl.String, "tie_rule": pl.String, "bars_held": pl.Int64,
    "mfe_R": pl.Float64, "mae_R": pl.Float64, "censored": pl.Boolean,
}


class Costs(Protocol):
    def slippage(self, ts: dt.datetime, side: int, kind: str) -> float: ...
    def commission(self, units: float) -> float: ...


class ZeroCosts:
    def slippage(self, ts: dt.datetime, side: int, kind: str) -> float:
        return 0.0

    def commission(self, units: float) -> float:
        return 0.0


@dataclass(frozen=True)
class _Tf:
    """Visible bars of one timeframe as numpy arrays (times are UTC epoch microseconds)."""

    open_us: np.ndarray
    close_us: np.ndarray
    px: dict[str, np.ndarray]
    n_hidden: int  # bars removed because they are sealed


def _us(col: pl.Series) -> np.ndarray:
    return col.dt.epoch("us").to_numpy()


def _prep_bars(bars: pl.DataFrame, cut: dt.datetime | None) -> _Tf:
    b = bars.sort("ts_close")
    hidden = 0
    if cut is not None:
        keep = b.filter(pl.col("ts_close") < cut)
        hidden = b.height - keep.height
        b = keep
    cols = {f"{s}_{k}": b[f"{s}_{k}"].to_numpy() for s in ("bid", "ask") for k in "ohlc"}
    return _Tf(_us(b["ts_open"]), _us(b["ts_close"]), cols, hidden)


def _dt(us: int) -> dt.datetime:
    return dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(microseconds=int(us))


def _hits(long: bool, o: np.ndarray, h: np.ndarray, l: np.ndarray, sl: float, tp: float):
    """Barrier touches on executable-side arrays: (sl_hit, tp_hit, sl_gap, tp_gap)."""
    if long:
        return l <= sl, h >= tp, o <= sl, o >= tp
    return h >= sl, l <= tp, o >= sl, o <= tp


def label_candidates(
    candidates: pl.DataFrame,
    bars: pl.DataFrame | Mapping[str, pl.DataFrame],
    s5: pl.DataFrame | None = None,
    *,
    horizon: int,
    max_wallclock: dt.timedelta | None = None,
    costs: Costs | None = None,
    units: float = 100_000.0,
    pip: float = 1e-4,
    purpose: str = "development",
    instrument: str = "EUR_USD",
    token: splits.UnsealToken | None = None,
    split: splits.SplitConfig = splits.SPLIT,
) -> pl.DataFrame:
    """Return `candidates` (same order, columns untouched) plus the label columns of OUT_SCHEMA.

    `bars`: one frame (used for every candidate) or {tf: frame}; columns of data/bars.py. `s5`: candles
    of data/candles.py (optional; without it every same-bar tie is stop-first).
    """
    if horizon < 1 or (max_wallclock is not None and max_wallclock <= dt.timedelta(0)) or units <= 0:
        raise ValueError("horizon >= 1, max_wallclock > 0 and units > 0 are required")
    missing = [c for c in REQUIRED if c not in candidates.columns]
    clash = [c for c in OUT_SCHEMA if c in candidates.columns]
    if missing or clash:
        raise ValueError(f"candidates missing {missing} / already have output columns {clash}")
    costs = costs or ZeroCosts()
    unsealed = token is not None and token.config == split
    cut = None if unsealed else split.sealed_start
    splits.check_instrument(instrument, purpose)
    tfs: dict[str, _Tf] = {}
    s5_ts = s5_px = None
    if s5 is not None and s5.height:
        s5 = s5.sort("ts")
        s5_ts = _us(s5["ts"])
        s5_px = {f"{s}_{k}": s5[f"{s}_{k}"].to_numpy() for s in ("bid", "ask") for k in "ohlc"}

    rows = []
    for cand in candidates.iter_rows(named=True):
        tf = cand["tf"]
        src = bars if isinstance(bars, pl.DataFrame) else bars[tf]
        if tf not in tfs:
            tfs[tf] = _prep_bars(src, cut)
        rows.append(_label_one(cand, tfs[tf], s5_ts, s5_px, horizon, max_wallclock, costs, units, pip))
    out = pl.DataFrame(rows, schema=OUT_SCHEMA, orient="row") if rows else pl.DataFrame(schema=OUT_SCHEMA)
    res = pl.concat([candidates, out], how="horizontal")
    visible = res.filter(pl.col("t0").is_not_null())
    splits.guard(visible, purpose, instrument=instrument, token=token if unsealed else None, split=split,
                 time_cols=("t0", "t1"))
    return res


def _empty(reason: str) -> tuple:
    return (0, None, None, None, None, None, None, None, reason, "none", 0, None, None, True)


def _label_one(cand, B: _Tf, s5_ts, s5_px, horizon, max_wc, costs, units, pip) -> tuple:
    d = cand["direction"]
    if d not in (1, -1):
        raise ValueError(f"direction must be +1/-1, got {d!r}")
    ref, sl0, tp0 = float(cand["entry_ref"]), float(cand["sl"]), float(cand["tp"])
    if (ref - sl0) * d <= 0 or (tp0 - ref) * d <= 0:
        raise ValueError(f"candidate {cand['candidate_id']!r}: sl/tp on the wrong side of entry_ref")
    long = d == 1
    known_us = int(_us(pl.Series([cand["known_at"]], dtype=pl.Datetime("us", "UTC")))[0])
    i0 = int(np.searchsorted(B.open_us, known_us, side="left"))  # first bar opening at/after known_at
    n = len(B.close_us)
    if i0 >= n:
        return _empty("censored_sealed" if B.n_hidden else "censored_data_end")
    # `known_at` is the decision bar's close, so bar i0 is t+1. Entry on the executable open.
    entry_open = _dt(B.open_us[i0])
    e_side, x_side = ("ask", "bid") if long else ("bid", "ask")
    E = float(B.px[f"{e_side}_o"][i0]) + d * costs.slippage(entry_open, d, "market")
    sl, tp = sl0, tp0
    if (E - sl) * d <= 0 or (tp - E) * d <= 0:  # filled at/beyond a barrier: not labelled, stays visible
        t = _dt(B.close_us[i0])
        return (0, None, None, t, t, entry_open, E, None, "entry_beyond_barrier", "none", 0, None, None, False)
    risk = (E - sl) * d  # 1R
    # vertical barrier index (inclusive) and whether it is visible
    iv = i0 + horizon - 1
    if max_wc is not None:
        t_lim = B.open_us[i0] + int(max_wc / dt.timedelta(microseconds=1))
        iv = min(iv, int(np.searchsorted(B.close_us, t_lim, side="left")))
    censored = iv + 1 > n - 1  # a time exit also needs the NEXT bar's open to fill on
    last = min(iv, n - 1)
    ox, hx, lx = (B.px[f"{x_side}_{k}"][i0 : last + 1] for k in "ohl")
    sl_hit, tp_hit, sl_gap, tp_gap = _hits(long, ox, hx, lx, sl, tp)
    anyhit = sl_hit | tp_hit
    tie = "none"
    exit_reason = None
    if anyhit.any():
        k = int(np.argmax(anyhit))
        j = i0 + k
        s, t = bool(sl_hit[k]), bool(tp_hit[k])
        if s and sl_gap[k]:
            hit, px = "sl", float(ox[k])
        elif t and tp_gap[k]:
            hit, px = "tp", float(ox[k])
        elif s and t:
            hit, px, tie = _break_tie(B, j, long, x_side, sl, tp, s5_ts, s5_px)
        else:
            hit, px = ("sl", sl) if s else ("tp", tp)
        exit_reason, censored = hit, False
        exit_bar = j
        px_exit = px
    elif censored:
        exit_bar, px_exit = last, None
        exit_reason = "censored_sealed" if B.n_hidden else "censored_data_end"
    else:
        # time barrier: decided at the close of bar iv, filled at the next bar's executable open
        # (long: bid, short: ask), exactly as the P2.2 engine fills a market close. Never at a close.
        exit_bar, exit_reason = iv + 1, "time"
        px_exit = float(B.px[f"{x_side}_o"][exit_bar])
    # excursions: a barrier-exit bar contributes only its exit price (intra-bar order unknown)
    # (a time exit's fill bar likewise contributes only its open, i.e. the exit price)
    full = slice(i0, exit_bar + 1) if censored else slice(i0, exit_bar)
    hi, lo = B.px[f"{x_side}_h"][full], B.px[f"{x_side}_l"][full]
    best = worst = 0.0
    if hi.size:
        best, worst = ((hi.max() - E), (E - lo.min())) if long else ((E - lo.min()), (hi.max() - E))
    if px_exit is not None:
        ex = (px_exit - E) * d
        best, worst = max(best, ex), max(worst, -ex)
    t0 = _dt(B.close_us[i0])
    t1 = _dt(B.close_us[exit_bar])
    bars_held = exit_bar - i0 + (0 if exit_reason == "time" else 1)  # bars whose range was exposed
    mfe, mae = max(float(best), 0.0) / risk, max(float(worst), 0.0) / risk
    if censored:
        return (0, None, None, t0, t1, entry_open, E, None, exit_reason, "none", bars_held, mfe, mae, True)
    kind = {"sl": "stop", "tp": "limit", "time": "market"}[exit_reason]
    ts_exit = _dt(B.open_us[exit_bar])
    px_net = px_exit - d * costs.slippage(ts_exit, -d, kind)
    pnl = (px_net - E) * d - 2.0 * costs.commission(units) / units
    label = {"tp": 1, "sl": -1, "time": 0}[exit_reason]
    return (label, pnl / risk, pnl / pip, t0, t1, entry_open, E, px_net, exit_reason, tie, bars_held, mfe, mae, False)


def _break_tie(B: _Tf, j: int, long: bool, x_side: str, sl: float, tp: float, s5_ts, s5_px):
    """Both barriers touched inside bar j. Returns (hit, exit_price, tie_rule)."""
    if s5_ts is None:
        return "sl", sl, "no_s5_stop_first"
    a, b = np.searchsorted(s5_ts, [B.open_us[j], B.close_us[j]], side="left")
    if b <= a:
        return "sl", sl, "no_s5_stop_first"
    o, h, l = (s5_px[f"{x_side}_{k}"][a:b] for k in "ohl")
    sl_hit, tp_hit, sl_gap, tp_gap = _hits(long, o, h, l, sl, tp)
    anyhit = sl_hit | tp_hit
    if not anyhit.any():  # S5 inconsistent with the bar: cannot order the touches
        return "sl", sl, "no_s5_stop_first"
    k = int(np.argmax(anyhit))
    s, t = bool(sl_hit[k]), bool(tp_hit[k])
    if s and sl_gap[k]:
        return "sl", float(o[k]), "s5"
    if t and tp_gap[k]:
        return "tp", float(o[k]), "s5"
    if s and t:
        return "sl", sl, "s5_same_candle_stop_first"
    return ("sl", sl, "s5") if s else ("tp", tp, "s5")
