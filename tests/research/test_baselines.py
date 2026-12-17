"""P2.5 baselines harness: SYNTHETIC bars and candidates only (no real data, no data/ reads)."""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from tcn_alpha.research import baselines as bl

UTC = dt.timezone.utc
M5 = dt.timedelta(minutes=5)
PIP = 1e-4


class FixedCosts:
    """Fake cost model: adverse slippage per kind (price units), no commission."""

    def __init__(self, market=0.2 * PIP, stop=0.2 * PIP, limit=0.0):
        self.k = {"market": market, "stop": stop, "limit": limit}

    def slippage(self, ts, side, kind):
        return self.k[kind]

    def commission(self, units):
        return 0.0


def to_bars(opens, highs, lows, closes, start, spread=0.0):
    """Mid OHLC arrays -> bid/ask M5 bars (bar i spans [start + i*5m, start + (i+1)*5m))."""
    n = len(opens)
    h = spread / 2
    cols = {"ts_open": [start + i * M5 for i in range(n)], "ts_close": [start + (i + 1) * M5 for i in range(n)]}
    for side, sgn in (("bid", -1), ("ask", 1)):
        for k, arr in zip("ohlc", (opens, highs, lows, closes)):
            cols[f"{side}_{k}"] = [float(v) + sgn * h for v in arr]
    return pl.DataFrame(cols).with_columns(pl.col("ts_open", "ts_close").dt.cast_time_unit("us").dt.replace_time_zone("UTC"))


def flat_bars(n, start=dt.datetime(2015, 3, 2, 8, 0, tzinfo=UTC), px=1.1):
    a = np.full(n, px)
    return to_bars(a, a, a, a, start)


def cand(bars, dec, cid, d=1, sl=-10, tp=10, extra=None):
    """Candidate decided on bar `dec` (known_at = its close); sl/tp in pips from the flat price."""
    ref = (bars["bid_c"][dec] + bars["ask_c"][dec]) / 2
    return {"candidate_id": cid, "known_at": bars["ts_close"][dec], "tf": "M5", "direction": d, "entry_ref": ref,
            "sl": ref - d * abs(sl) * PIP,
            "tp": ref + d * abs(tp) * PIP, "warmup": False, **(extra or {})}


def frame(rows):
    return pl.DataFrame(rows).with_columns(pl.col("known_at").dt.cast_time_unit("us"))


# ---- killzones and exclusions -------------------------------------------------------------------
def test_killzone_labels_follow_ny_clock_across_dst():
    ts = pl.Series([dt.datetime(2015, 1, 6, 7, 0, tzinfo=UTC),    # 02:00 NY winter -> london
                    dt.datetime(2015, 7, 7, 6, 0, tzinfo=UTC),    # 02:00 NY summer -> london
                    dt.datetime(2015, 7, 7, 7, 0, tzinfo=UTC),    # 03:00 NY -> london
                    dt.datetime(2015, 7, 7, 17, 0, tzinfo=UTC),   # 13:00 NY -> none
                    dt.datetime(2015, 7, 7, 18, 0, tzinfo=UTC)],  # 14:00 NY -> ny_pm
                   dtype=pl.Datetime("us", "UTC"))
    assert bl.killzone_labels(ts).to_list() == ["london", "london", "london", "none", "ny_pm"]


def test_excludes_censored_warmup_and_entry_beyond_barrier():
    bars = flat_bars(10)
    rows = [
        cand(bars, 0, "ok"),
        cand(bars, 0, "warm", extra={"warmup": True}),
        cand(bars, 8, "cens"),  # vertical barrier (horizon 5) lies beyond the data
        {**cand(bars, 0, "gap"), "entry_ref": 1.0995, "tp": 1.1000},  # ask open already at TP
        {**cand(bars, 9, "late")},  # no entry bar at all -> null t0/t1
    ]
    lab = bl.label_set(frame(rows), bars, None, bl.BaselineConfig(horizon=5, k_draws=1))
    usable, counts = bl.split_usable(lab)
    assert usable["candidate_id"].to_list() == ["ok"]
    assert counts == {"warmup": 1, "null_t0_t1": 1, "censored": 1, "entry_beyond_barrier": 1}
