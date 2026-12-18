"""P2.6 time / volatility PIVOT experiment (Gate 2 amendment d-0c31 (d)). Pre-registered; implemented exactly.

Question: do time-of-day / event windows carry a move big enough to pay the spread, versus all other hours?

Buckets (each vs "all other hours"; every start is DST-correct via the tz database, never fixed UTC offsets)
  kz_asia, kz_london, kz_ny_am, kz_london_close, kz_ny_pm : `smc.sessions.KILLZONES`, start = NY wall-clock start,
                              interval = [start, start + length)
  london_open   start 08:00 Europe/London, interval 60 min
  ny_0830       start 08:30 America/New_York (US data releases), interval 30 min
  london_fix    start 15:55 Europe/London, interval 10 min (sessions.py fix window 15:55-16:05; fix is 16:00)
  rollover      start 16:55 America/New_York, interval 15 min (sessions.py rollover window: 17:00 -5/+10 min)
  news          per calendar event: start = ts - 15 min if scheduled else ts; interval to ts + 30 min
                (sessions.DEFAULT_TIER = (15, 30); unscheduled events are never known in advance)

Anchors: the measurement starts at the CLOSE of the bar whose ts_close == bucket start instant T (the quote at T) and
ends at the close of the bar with ts_close == T + h, h in {30, 60} minutes. Starts or ends with no bar exactly there
are dropped (weekends, holes, a TF that does not divide the start such as H1 for 15:55). Control ("other hours")
starts: every bar close on the UTC :00/:30 grid whose window [s, s + h] does not overlap any interval of the bucket.

Metrics (pips; EURUSD pip = 1e-4)
  abs_move   |mid_c[T+h] - mid_c[T]|
  cost_exec  (spread[T] + spread[T+h]) / 2: the spread actually paid crossing at entry and exit (bid/ask bars)
  exec_abs   abs_move - cost_exec = bid/ask P&L of the best-direction trade (PRIMARY, with ratio = abs_move / cost_exec)
  net_abs    abs_move - cost_fn(T): the cost model's round trip (CROSS-CHECK only; do not mix with exec_abs)
Test: mean abs_move bucket minus mean abs_move other hours, PAIRED block bootstrap (blocks of `block_days` UTC days,
resampled jointly for bucket and control so shared volatility cancels). Blocks, not single days, because |move| has
volatility clustering (serial dependence) and heavy tails; the bootstrap makes no normality assumption. BH q-values
over ALL tests of the run (buckets x horizons + directional x horizons).
SURVIVES = mean abs_move >= 1.5 x mean cost_exec AND diff > 0 AND q < 0.05.

Directional test (ONE): London open (08:00 Europe/London = L). Signal bar = bar closing at L + tf; direction =
sign(mid_c - mid_o) of that bar (0 -> no trade). Entry at the executable close of the NEXT bar (ts_close = L + 2 tf;
long buys ask, short sells bid), exit at ts_close = L + h at the opposite side. exec_pips = P&L net of the spread; net_pips
= mid P&L - cost_fn(entry) as cross-check. Test: mean exec_pips > 0, block bootstrap vs zero. Same BH family.
PIVOT (bucket test) survives if any bucket x horizon survives; the directional test is reported on its own line.
Overall PIVOT (user decision after d-0c31): BOTH a surviving bucket AND the directional test are required.
Era split (d-d3c6 #5): `diff_pre` / `diff_post` by start time vs 2013-01-01 UTC and `same_sign`.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from tcn_alpha.research import detector_experiments as de
from tcn_alpha.smc.sessions import KILLZONES, ROLLOVER_MIN

UTC = dt.timezone.utc
NY, LON = ZoneInfo("America/New_York"), ZoneInfo("Europe/London")
MIN_RATIO, ALPHA = 1.5, 0.05
NEWS_BEFORE_MIN, NEWS_AFTER_MIN = 15, 30
EXPERIMENT = "p2_6_time_vol"
_ERA = de.ERA_CUT.timestamp()
_RESULT = de.RESULT_KEYS | {"n_bucket", "n_other", "mean_abs", "mean_abs_other", "mean_cost_exec", "mean_cost_model",
                            "ratio_exec", "ratio_model", "mean_exec_abs", "mean_net_abs", "survives", "survives_model",
                            "mean_exec", "mean_net", "n"}


def _local(d: dt.date, tz: ZoneInfo, minute: int) -> float:
    return dt.datetime(d.year, d.month, d.day, minute // 60, minute % 60, tzinfo=tz).astimezone(UTC).timestamp()


def build_buckets(t0: dt.datetime, t1: dt.datetime, news_events: pl.DataFrame | None) -> dict[str, np.ndarray]:
    """name -> array (k, 2) of [start, end) epoch seconds for local dates covering [t0, t1]."""
    days = [t0.date() + dt.timedelta(days=i) for i in range(-1, (t1.date() - t0.date()).days + 2)]
    spec = {f"kz_{k}": (NY, s, e - s) for k, (s, e) in KILLZONES.items()}
    spec.update({"london_open": (LON, 8 * 60, 60), "ny_0830": (NY, 8 * 60 + 30, 30), "london_fix": (LON, 15 * 60 + 55, 10),
                 "rollover": (NY, ROLLOVER_MIN - 5, 15)})
    out = {n: np.array([[_local(d, tz, m), _local(d, tz, m) + 60 * ln] for d in days], float) for n, (tz, m, ln) in spec.items()}
    if news_events is not None and news_events.height:
        ev = news_events.sort("ts")
        ts = np.array([t.timestamp() for t in ev["ts"].to_list()])
        sched = np.array(ev["scheduled"].to_list(), bool)
        out["news"] = np.stack([ts - 60 * NEWS_BEFORE_MIN * sched, ts + 60 * NEWS_AFTER_MIN], axis=1)
    return out


def _merge(iv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    iv = iv[np.argsort(iv[:, 0], kind="stable")]
    s, e = [], []
    for a, b in iv:
        if s and a <= e[-1]:
            e[-1] = max(e[-1], b)
        else:
            s.append(a), e.append(b)
    return np.array(s), np.array(e)


def _overlaps(starts: np.ndarray, h_s: float, iv: np.ndarray) -> np.ndarray:
    """True where [s, s + h_s] overlaps any interval of iv."""
    bs, be = _merge(iv)
    k = np.searchsorted(be, starts, side="right")  # first merged interval ending after s
    ok = k < len(bs)
    return ok & (bs[np.minimum(k, len(bs) - 1)] < starts + h_s)


class _Series:
    def __init__(self, ba: de.BarArrays, cost_fn: de.CostFn) -> None:
        self.ba, self.cost_fn = ba, cost_fn
        self.ts = np.array([int(t.timestamp()) for t in ba.ts], dtype=np.int64)
        self._cost: dict[int, float] = {}

    def at(self, sec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = np.searchsorted(self.ts, sec)
        ok = (k < len(self.ts)) & (self.ts[np.minimum(k, len(self.ts) - 1)] == sec)
        return np.where(ok, k, 0), ok

    def model_cost(self, start_s: np.ndarray) -> np.ndarray:
        out = np.empty(len(start_s))
        for n, s in enumerate(start_s.tolist()):
            if s not in self._cost:
                self._cost[s] = float(self.cost_fn(dt.datetime.fromtimestamp(s, UTC)))
            out[n] = self._cost[s]
        return out

    def windows(self, start_s: np.ndarray, h_min: int) -> pl.DataFrame:
        ba = self.ba
        start_s = np.unique(np.asarray(start_s, np.int64))
        i, oi = self.at(start_s)
        j, oj = self.at(start_s + 60 * h_min)
        ok = oi & oj
        start_s, i, j = start_s[ok], i[ok], j[ok]
        pip = de.PIP
        abs_move = np.abs(ba.mid_c[j] - ba.mid_c[i]) / pip
        cost = ((ba.ask_c[i] - ba.bid_c[i]) + (ba.ask_c[j] - ba.bid_c[j])) / 2 / pip
        return pl.DataFrame({"start": start_s, "abs_move": abs_move, "cost_exec": cost,
                             "cost_model": self.model_cost(start_s), "post2013": start_s >= _ERA})


def block_ids(start_s: np.ndarray, block_days: int) -> np.ndarray:
    return (np.asarray(start_s, np.int64) // 86400) // block_days


def paired_block_bootstrap(a: np.ndarray, a_blk: np.ndarray, b: np.ndarray, b_blk: np.ndarray, *, n_boot: int, seed: int,
                           alpha: float = 0.05) -> dict[str, float]:
    """diff = mean(a) - mean(b); blocks resampled jointly for both groups (shared volatility cancels)."""
    nan = {"diff": math.nan, "ci_lo": math.nan, "ci_hi": math.nan, "p": math.nan}
    if not len(a) or not len(b):
        return nan
    blocks = np.union1d(a_blk, b_blk)
    pos = lambda x: np.searchsorted(blocks, x)  # noqa: E731
    k = len(blocks)
    sa, na = np.bincount(pos(a_blk), a, k), np.bincount(pos(a_blk), minlength=k).astype(float)
    sb, nb = np.bincount(pos(b_blk), b, k), np.bincount(pos(b_blk), minlength=k).astype(float)
    rng, boot = np.random.default_rng(seed), np.empty(n_boot)
    for s0 in range(0, n_boot, 500):
        pick = rng.integers(0, k, size=(min(500, n_boot - s0), k))
        with np.errstate(invalid="ignore", divide="ignore"):
            boot[s0:s0 + pick.shape[0]] = sa[pick].sum(1) / na[pick].sum(1) - sb[pick].sum(1) / nb[pick].sum(1)
    boot = boot[~np.isnan(boot)]
    if not len(boot):
        return nan
    p = min(1.0, 2 * (min((boot <= 0).sum(), (boot >= 0).sum()) + 1) / (len(boot) + 1))
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(a.mean() - b.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "p": float(p)}


def _same(pre: float, post: float):
    return None if math.isnan(pre) or math.isnan(post) else bool(pre * post > 0)


def _mean(x: np.ndarray) -> float:
    return float(np.mean(x)) if len(x) else math.nan


def directional_trades(ser: _Series, anchors: np.ndarray, h_min: int) -> pl.DataFrame:
    """London-open first-move trades (see module doc). `anchors` = epoch seconds of L."""
    ba, tf = ser.ba, int(round(ba_step(ser)))
    isig, osig = ser.at(anchors + tf)
    ient, oent = ser.at(anchors + 2 * tf)
    iex, oex = ser.at(anchors + 60 * h_min)
    body = ba.mid_c[isig] - ba.mid_o[isig]
    d = np.sign(body).astype(int)
    ok = osig & oent & oex & (d != 0) & (2 * tf < 60 * h_min)
    a, i, j, d = anchors[ok], ient[ok], iex[ok], d[ok]
    pip = de.PIP
    ex = np.where(d > 0, ba.bid_c[j] - ba.ask_c[i], ba.bid_c[i] - ba.ask_c[j]) / pip
    gross = d * (ba.mid_c[j] - ba.mid_c[i]) / pip
    ent_s = a + 2 * tf
    return pl.DataFrame({"start": a, "direction": d, "exec_pips": ex, "net_pips": gross - ser.model_cost(ent_s),
                         "post2013": a >= _ERA})


def ba_step(ser: _Series) -> float:
    return ser.ba.step_s


@dataclass
class TimeVolResult:
    buckets: pl.DataFrame
    directional: pl.DataFrame
    pivot_survives: bool
    directional_survives: bool
    meta: dict = field(default_factory=dict)


def time_vol_experiment(bars: pl.DataFrame, news_events: pl.DataFrame | None, cost_fn: de.CostFn, *,
                        horizons: Sequence[int] = (30, 60), n_boot: int = de.N_BOOT_DEFAULT, seed: int = 0,
                        block_days: int = 5, min_n: int = 20, min_ratio: float = MIN_RATIO, alpha: float = ALPHA,
                        dev_end: dt.datetime | None = None, log_path: Path | None = None,
                        log: bool = True) -> TimeVolResult:
    """Pipeline entry. `bars`: bars schema (ts_close, mid_o/h/l/c, bid_c, ask_c) sorted or not; `news_events`: frame with
    `ts` (UTC) and `scheduled` (bool) as `data.news.load_events()` returns, or None (no news bucket); `cost_fn`: entry
    timestamp -> model round-trip pips (`detector_experiments.model_cost`). `dev_end` (default: splits dev_end) is a
    guard: bars at or after it raise ValueError (sealed holdout is never touched). Trials are logged only with an
    explicit `log_path` (or log=False)."""
    if dev_end is None:
        from tcn_alpha.data import splits
        dev_end = splits.SPLIT.dev_end
    ba = de.BarArrays.from_frame(bars)
    if ba.ts[-1] >= dev_end:
        raise ValueError(f"bars reach {ba.ts[-1]} >= dev_end {dev_end}: development years only")
    ser = _Series(ba, cost_fn)
    buckets = build_buckets(ba.ts[0], ba.ts[-1], news_events)
    grid = ser.ts[ser.ts % 1800 == 0]
    rows: list[dict] = []
    for h in horizons:
        ctl_all = ser.windows(grid, h)
        for name, iv in buckets.items():
            starts = np.unique(iv[:, 0].astype(np.int64))
            obs = ser.windows(starts, h)
            cs = ctl_all["start"].to_numpy()
            ctl = ctl_all.filter(~_overlaps(cs, 60.0 * h, iv)) if len(cs) else ctl_all
            rows.append(_bucket_row(name, h, obs, ctl, n_boot, seed, block_days, min_n, min_ratio))
    drows = []
    anchors = buckets["london_open"][:, 0].astype(np.int64)
    for h in horizons:
        t = directional_trades(ser, anchors, h)
        r = de.cluster_bootstrap(t["exec_pips"].to_numpy(), block_ids(t["start"].to_numpy(), block_days),
                                 n_boot=n_boot, seed=seed)
        pre = _mean(t.filter(~pl.col("post2013"))["exec_pips"].to_numpy())
        post = _mean(t.filter(pl.col("post2013"))["exec_pips"].to_numpy())
        drows.append({"experiment": EXPERIMENT, "bucket": "london_open_first_move", "horizon": h, "n": r["n_a"],
                      "mean_exec": r["mean_a"], "mean_net": _mean(t["net_pips"].to_numpy()), "ci_lo": r["ci_lo"],
                      "ci_hi": r["ci_hi"], "p": r["p"], "diff_pre": pre, "diff_post": post, "same_sign": _same(pre, post)})
    fam = rows + drows
    for r, q in zip(fam, de.bh_qvalues([r["p"] for r in fam])):
        r["q"] = float(q)
    for r in rows:
        r["survives"] = bool(r["n_bucket"] >= min_n and r["diff"] > 0 and r["ratio_exec"] >= min_ratio and r["q"] < alpha)
    for r in drows:
        r["survives"] = bool(r["n"] >= min_n and r["mean_exec"] > 0 and r["q"] < alpha)
    params = {"horizons": list(horizons), "n_boot": n_boot, "seed": seed, "block_days": block_days, "min_n": min_n,
              "min_ratio": min_ratio, "alpha": alpha}
    de.log_comparisons(EXPERIMENT, params, fam, log_path=log_path, enabled=log, result_keys=_RESULT)
    return TimeVolResult(pl.DataFrame(rows), pl.DataFrame(drows), any(r["survives"] for r in rows),
                         any(r["survives"] for r in drows),
                         {"params": params, "n_tests": len(fam), "news_bucket": "news" in buckets})


def _bucket_row(name, h, obs, ctl, n_boot, seed, block_days, min_n, min_ratio) -> dict:
    a, b = obs["abs_move"].to_numpy(), ctl["abs_move"].to_numpy()
    base = {"experiment": EXPERIMENT, "bucket": name, "horizon": h, "n_bucket": len(a), "n_other": len(b)}
    if len(a) < min_n or len(b) < min_n:
        nan = math.nan
        return {**base, "mean_abs": _mean(a), "mean_abs_other": _mean(b), "diff": nan, "ci_lo": nan, "ci_hi": nan, "p": nan,
                "mean_cost_exec": _mean(obs["cost_exec"].to_numpy()), "mean_cost_model": _mean(obs["cost_model"].to_numpy()),
                "ratio_exec": nan, "ratio_model": nan, "mean_exec_abs": nan, "mean_net_abs": nan, "diff_pre": nan,
                "diff_post": nan, "same_sign": None, "survives_model": False}
    r = paired_block_bootstrap(a, block_ids(obs["start"].to_numpy(), block_days), b,
                               block_ids(ctl["start"].to_numpy(), block_days), n_boot=n_boot, seed=seed)
    ce, cm = _mean(obs["cost_exec"].to_numpy()), _mean(obs["cost_model"].to_numpy())
    eras = []
    for post in (False, True):
        o, c = obs.filter(pl.col("post2013") == post), ctl.filter(pl.col("post2013") == post)
        eras.append(_mean(o["abs_move"].to_numpy()) - _mean(c["abs_move"].to_numpy()) if o.height and c.height else math.nan)
    return {**base, "mean_abs": float(a.mean()), "mean_abs_other": float(b.mean()), **r, "mean_cost_exec": ce,
            "mean_cost_model": cm, "ratio_exec": float(a.mean()) / ce if ce > 0 else math.inf,
            "ratio_model": float(a.mean()) / cm if cm > 0 else math.inf, "mean_exec_abs": float(a.mean()) - ce,
            "mean_net_abs": float(a.mean()) - cm, "diff_pre": eras[0], "diff_post": eras[1], "same_sign": _same(*eras),
            "survives_model": bool(float(a.mean()) >= min_ratio * cm and r["diff"] > 0)}


def render_markdown(res: TimeVolResult, digits: int = 3) -> str:
    """Report with explicit PIVOT lines (d-0c31 (d))."""
    out = ["# P2.6 time / volatility PIVOT test", "",
           f"min ratio mean|move| / round-trip exec cost = {res.meta['params']['min_ratio']}, BH q < "
           f"{res.meta['params']['alpha']} over {res.meta['n_tests']} tests; anchors and definitions: see "
           "`tcn_alpha.research.time_vol` docstring.", "", "## Buckets vs all other hours", ""]
    for r in res.buckets.iter_rows(named=True):
        out.append(f"- {r['bucket']} h={r['horizon']}m: " + ("survives" if r["survives"] else "does not survive")
                   + f" | n={r['n_bucket']}/{r['n_other']} mean|move|={_f(r['mean_abs'], digits)} other={_f(r['mean_abs_other'], digits)} "
                   f"cost_exec={_f(r['mean_cost_exec'], digits)} ratio={_f(r['ratio_exec'], digits)} "
                   f"q={_f(r['q'], 4)} same_sign_2013={r['same_sign']} | model-cost cross-check ratio="
                   f"{_f(r['ratio_model'], digits)} ({'ok' if r['survives_model'] else 'fails'})")
    out += ["", "## Directional: first move after London open", ""]
    for r in res.directional.iter_rows(named=True):
        out.append(f"- h={r['horizon']}m: " + ("survives" if r["survives"] else "does not survive")
                   + f" | n={r['n']} mean exec_pips={_f(r['mean_exec'], digits)} net_pips(model)={_f(r['mean_net'], digits)} "
                   f"q={_f(r['q'], 4)} same_sign_2013={r['same_sign']}")
    out += ["", f"PIVOT test (time/vol buckets): {'survives' if res.pivot_survives else 'does not survive'}",
            f"PIVOT test (directional): {'survives' if res.directional_survives else 'does not survive'}",
            f"PIVOT test (overall, both required): {'survives' if res.pivot_survives and res.directional_survives else 'does not survive'}", ""]
    return "\n".join(out)


def _f(v, d) -> str:
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"
