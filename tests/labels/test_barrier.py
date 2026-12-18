"""P2.4 triple-barrier labels: synthetic M5 bars and S5 candles only (no real data)."""

import datetime as dt

import polars as pl
import pytest

from tcn_alpha.data import splits
from tcn_alpha.labels.barrier import label_candidates
from tcn_alpha.validation.cv import average_uniqueness, walk_forward_folds

UTC = dt.timezone.utc
T0 = dt.datetime(2020, 1, 6, 0, 0, tzinfo=UTC)
M5 = dt.timedelta(minutes=5)
S5D = dt.timedelta(seconds=5)
PRICE = [f"{s}_{k}" for s in ("bid", "ask") for k in "ohlc"]
FLAT = (1.1000, 1.1000, 1.1000, 1.1000)


def _px(o, h, l, c, spread):
    half = spread / 2
    return {f"{s}_{k}": v + sign * half for s, sign in (("bid", -1), ("ask", 1)) for k, v in zip("ohlc", (o, h, l, c))}


def make_bars(mids, spread=0.0, start=T0):
    """mids: list of (o, h, l, c) mid tuples; bar i spans [start + i*5m, start + (i+1)*5m)."""
    rows = [
        {"ts_open": start + i * M5, "ts_close": start + (i + 1) * M5, **_px(*m, spread)} for i, m in enumerate(mids)
    ]
    return pl.DataFrame(rows).with_columns(pl.col("ts_open", "ts_close").dt.cast_time_unit("us").dt.replace_time_zone("UTC"))


def make_s5(bar_index, mids, spread=0.0, start=T0):
    """12 S5 candles per M5 bar; `mids` maps candle number -> (o,h,l,c); others are flat."""
    rows = [
        {"ts": start + bar_index * M5 + k * S5D, **_px(*mids.get(k, FLAT), spread)} for k in range(60)
    ]
    return pl.DataFrame(rows).with_columns(pl.col("ts").dt.cast_time_unit("us").dt.replace_time_zone("UTC"))


def cand(known_bar=0, direction=1, sl=1.0990, tp=1.1020, ref=1.1000, cid="c", extra=None):
    """Decision bar `known_bar` closes at known_at; the candidate enters on the next bar."""
    return {
        "candidate_id": cid, "known_at": T0 + (known_bar + 1) * M5, "tf": "M5", "direction": direction,
        "entry_ref": ref, "sl": sl, "tp": tp, "tag": "kept", **(extra or {}),
    }


def run(cands, bars, s5=None, **kw):
    kw.setdefault("horizon", 5)
    cands = cands if isinstance(cands, list) else [cands]
    return label_candidates(pl.DataFrame(cands).with_columns(pl.col("known_at").dt.cast_time_unit("us")),
                            bars, s5, **kw)


def one(df):
    assert df.height == 1
    return df.row(0, named=True)


def test_tp_first():
    r = one(run(cand(), make_bars([FLAT, (1.1000, 1.1025, 1.0995, 1.1020), FLAT])))
    assert (r["label"], r["exit_reason"], r["tie_rule"], r["bars_held"]) == (1, "tp", "none", 1)
    assert r["ret_R"] == pytest.approx(2.0) and r["ret_pips"] == pytest.approx(20.0)
    assert r["mfe_R"] == pytest.approx(2.0) and r["mae_R"] == pytest.approx(0.0)
    assert r["censored"] is False and r["tag"] == "kept"


def test_sl_first():
    r = one(run(cand(), make_bars([FLAT, (1.1000, 1.1010, 1.0985, 1.1000), FLAT])))
    assert (r["label"], r["exit_reason"]) == (-1, "sl")
    assert r["ret_R"] == pytest.approx(-1.0) and r["ret_pips"] == pytest.approx(-10.0)
    assert r["mae_R"] == pytest.approx(1.0)


def test_time_barrier():
    mids = [FLAT, (1.1000, 1.1005, 1.0996, 1.1002), (1.1002, 1.1008, 1.1000, 1.1004), (1.1004, 1.1006, 1.1001, 1.1005), (1.1005, 1.1005, 1.1005, 1.1005)]
    r = one(run(cand(), make_bars(mids), horizon=3))
    assert (r["label"], r["exit_reason"], r["bars_held"], r["censored"]) == (0, "time", 3, False)
    assert r["ret_R"] == pytest.approx(0.5)  # decided at the 3rd bar's close, filled at the next open 1.1005
    assert r["mfe_R"] == pytest.approx(0.8) and r["mae_R"] == pytest.approx(0.4)


def test_wallclock_barrier_is_sooner_than_horizon():
    r = one(run(cand(), make_bars([FLAT] * 8), horizon=6, max_wallclock=dt.timedelta(minutes=10)))
    assert (r["exit_reason"], r["bars_held"]) == ("time", 2)


def test_bid_ask_sides_long_and_short():
    spread = 0.0002
    # Long: E = ask open 1.1001 -> SL 1.1000 / TP 1.1021, both tested on BID.
    up = (1.1000, 1.10205, 1.1005, 1.1010)  # ask_h=1.10215 would hit TP, bid_h=1.10195 does not
    r = one(run(cand(), make_bars([FLAT, up, FLAT], spread), horizon=1))
    assert r["entry_price"] == pytest.approx(1.1001) and r["exit_reason"] == "time"
    r = one(run(cand(), make_bars([FLAT, (1.1000, 1.1022, 1.1005, 1.1010)], spread), horizon=1))
    assert r["exit_reason"] == "tp"
    # Short: E = bid open 1.0999 -> SL 1.1009 / TP 1.0979, both tested on ASK.
    s = dict(direction=-1, sl=1.1010, tp=1.0980)
    dn = (1.1000, 1.1002, 1.09795, 1.0990)  # bid_l=1.09785 would hit TP, ask_l=1.09805 does not
    r = one(run(cand(**s), make_bars([FLAT, dn, FLAT], spread), horizon=1))
    assert r["entry_price"] == pytest.approx(1.0999) and r["exit_reason"] == "time"
    r = one(run(cand(**s), make_bars([FLAT, (1.1000, 1.1002, 1.09775, 1.0990)], spread), horizon=1))
    assert r["exit_reason"] == "tp" and r["ret_R"] == pytest.approx(0.0019 / 0.0011)
    # a long whose mid never moves loses the spread by the time barrier
    r = one(run(cand(), make_bars([FLAT, FLAT, FLAT], spread), horizon=1))
    assert r["ret_pips"] == pytest.approx(-2.0)


def test_entry_is_next_bar_never_known_at():
    bars = make_bars([(1.2000, 1.2000, 1.2000, 1.2000), (1.1000, 1.1005, 1.0995, 1.1000), FLAT])
    c = cand()
    r = one(run(c, bars, horizon=2))
    assert r["entry_price"] == pytest.approx(1.1000)  # not the decision bar's 1.2000
    assert r["entry_ts"] == T0 + M5 and r["t0"] > c["known_at"] and r["t0"] == T0 + 2 * M5


def test_same_bar_tie_resolved_by_s5_order():
    tie_bar = (1.1000, 1.1025, 1.0985, 1.1000)
    bars = make_bars([FLAT, tie_bar, FLAT])
    tp_early = make_s5(1, {3: (1.1000, 1.1022, 1.1000, 1.1022), 6: (1.1022, 1.1022, 1.0985, 1.0990)})
    r = one(run(cand(), bars, tp_early))
    assert (r["label"], r["tie_rule"]) == (1, "s5")
    sl_early = make_s5(1, {3: (1.1000, 1.1000, 1.0985, 1.0990), 6: (1.0990, 1.1025, 1.0990, 1.1025)})
    r = one(run(cand(), bars, sl_early))
    assert (r["label"], r["tie_rule"], r["ret_R"]) == (-1, "s5", pytest.approx(-1.0))


def test_same_s5_candle_is_stop_first():
    bars = make_bars([FLAT, (1.1000, 1.1025, 1.0985, 1.1000), FLAT])
    r = one(run(cand(), bars, make_s5(1, {4: (1.1000, 1.1025, 1.0985, 1.1000)})))
    assert (r["label"], r["tie_rule"]) == (-1, "s5_same_candle_stop_first")


def test_missing_s5_is_stop_first():
    bars = make_bars([FLAT, (1.1000, 1.1025, 1.0985, 1.1000), FLAT])
    for s5 in (None, make_s5(7, {})):  # no S5 at all / S5 elsewhere in time
        r = one(run(cand(), bars, s5))
        assert (r["label"], r["tie_rule"]) == (-1, "no_s5_stop_first")


def test_gap_through_stop_exits_at_open():
    r = one(run(cand(), make_bars([FLAT, FLAT, (1.0970, 1.0975, 1.0965, 1.0970)])))
    assert (r["label"], r["exit_reason"], r["bars_held"]) == (-1, "sl", 2)
    assert r["exit_price"] == pytest.approx(1.0970) and r["ret_R"] == pytest.approx(-3.0)


def test_gap_through_stop_short_and_tp_gap_price_improvement():
    r = one(run(cand(direction=-1, sl=1.1010, tp=1.0980), make_bars([FLAT, FLAT, (1.1030, 1.1035, 1.1028, 1.1030)])))
    assert r["exit_price"] == pytest.approx(1.1030) and r["ret_R"] == pytest.approx(-3.0)
    r = one(run(cand(), make_bars([FLAT, FLAT, (1.1030, 1.1035, 1.1028, 1.1030)])))
    assert (r["exit_reason"], r["ret_R"]) == ("tp", pytest.approx(3.0))


def test_censored_when_data_ends():
    r = one(run(cand(), make_bars([FLAT] * 4), horizon=10))
    assert r["censored"] is True and r["exit_reason"] == "censored_data_end" and r["label"] == 0
    assert r["ret_R"] is None and r["bars_held"] == 3 and r["t1"] == T0 + 4 * M5
    # no entry bar at all: still returned, flagged, never dropped
    out = run(cand(known_bar=3), make_bars([FLAT] * 4))
    assert out.height == 1 and one(out)["censored"] and one(out)["t0"] is None


def _split():
    return splits.SplitConfig(
        # development covers every pre-sealed bar, so purpose="development" is in range under the strict guard
        dev_start=dt.datetime(2019, 1, 1, tzinfo=UTC), dev_end=T0 + 4 * M5 - dt.timedelta(microseconds=1),
        val_start=T0 + 4 * M5 - dt.timedelta(microseconds=1), val_end=T0 + 4 * M5, sealed_start=T0 + 4 * M5,
    )


def test_censored_when_next_bar_is_sealed(tmp_path):
    sp, bars = _split(), make_bars([FLAT] * 8)  # bars 0..2 close before sealed_start (T0+20m)
    r = one(run(cand(), bars, horizon=6, split=sp))
    assert (r["censored"], r["exit_reason"]) == (True, "censored_sealed")
    assert r["t1"] < sp.sealed_start
    r = one(run(cand(known_bar=2), bars, horizon=2, split=sp))  # entry bar itself would be sealed
    assert r["censored"] and r["exit_reason"] == "censored_sealed" and r["t0"] is None
    tok = splits.unseal("test", sp, ledger=tmp_path / "ledger.jsonl")
    r = one(run(cand(), bars, horizon=6, split=sp, token=tok, purpose="holdout"))  # a token only opens the holdout purpose
    assert r["censored"] is False and r["exit_reason"] == "time" and r["t1"] >= sp.sealed_start


class StrictCosts:
    """P2.1 contract: side is +1/-1, kind market|stop|limit, magnitude >= 0, raises on anything else."""

    def __init__(self, slip=0.0001, comm=1.0):
        self.slip, self.comm, self.calls = slip, comm, []

    def slippage(self, ts, side, kind):
        if side not in (1, -1) or isinstance(side, bool) or kind not in ("market", "stop", "limit"):
            raise ValueError(f"bad side/kind {side!r}/{kind!r}")
        self.calls.append((side, kind))
        return 0.0 if kind == "limit" else self.slip

    def commission(self, units):
        return self.comm


def test_costs_reduce_ret_r_and_use_p21_contract():
    bars = make_bars([FLAT, (1.1000, 1.1030, 1.0995, 1.1020), FLAT])
    base = one(run(cand(), bars))
    c = StrictCosts()
    paid = one(run(cand(), bars, costs=c))
    assert paid["ret_R"] < base["ret_R"] and paid["ret_pips"] < base["ret_pips"]
    # absolute barriers: E = 1.1001, TP 1.1020 (limit, 0 slip) -> 19 pips - 2 x 1.0/100000 (0.2 pip); 1R = 11 pips
    assert paid["entry_price"] == pytest.approx(1.1001)
    assert paid["ret_pips"] == pytest.approx(19.0 - 0.2) and paid["ret_R"] == pytest.approx(18.8 / 11)
    assert c.calls == [(1, "market"), (-1, "limit")]
    # SL exit: stop slippage on the sell side; entry slippage already moved R
    c = StrictCosts()
    sl = one(run(cand(), make_bars([FLAT, (1.1000, 1.1005, 1.0985, 1.1000)]), costs=c))
    assert c.calls == [(1, "market"), (-1, "stop")]
    assert sl["ret_pips"] == pytest.approx(-(11.0 + 1.0) - 0.2) and sl["ret_R"] == pytest.approx(-12.2 / 11)
    # time exit pays market slippage on both legs; short mirrors the signs
    flat = make_bars([FLAT, FLAT, FLAT])
    assert one(run(cand(), flat, costs=StrictCosts(), horizon=1))["ret_pips"] == pytest.approx(-2.2)
    c = StrictCosts()
    one(run(cand(direction=-1, sl=1.1010, tp=1.0980), flat, costs=c, horizon=1))
    assert c.calls == [(-1, "market"), (1, "market")]


def test_entry_beyond_barrier_is_visible_and_unlabelled():
    for c, gap in ((cand(), (1.0980, 1.0985, 1.0975, 1.0980)),  # long fills below SL
                   (cand(), (1.1030, 1.1035, 1.1028, 1.1030)),  # long fills above TP
                   (cand(direction=-1, sl=1.1010, tp=1.0980), (1.1020, 1.1025, 1.1018, 1.1020))):
        r = one(run(c, make_bars([FLAT, gap, FLAT])))
        assert (r["label"], r["exit_reason"], r["censored"]) == (0, "entry_beyond_barrier", False)
        assert r["ret_R"] is None and r["ret_pips"] is None and r["bars_held"] == 0
        assert r["t0"] == r["t1"] == T0 + 2 * M5 and r["t0"] > c["known_at"]


def test_entry_bar_full_range_checked_after_fill():
    # barrier touched inside the entry bar itself (its range follows the open fill)
    r = one(run(cand(), make_bars([FLAT, (1.1000, 1.1025, 1.0995, 1.1020)])))
    assert (r["exit_reason"], r["bars_held"]) == ("tp", 1)


def test_t0_t1_feed_cv_and_uniqueness():
    bars = make_bars([FLAT] * 30)
    cands = [cand(known_bar=k, cid=f"c{k}") for k in range(0, 20, 2)]
    out = run(cands, bars, horizon=4)
    assert out.filter(pl.col("t0") <= pl.col("known_at")).is_empty() and (out["t1"] >= out["t0"]).all()
    grid = bars["ts_close"].to_list()
    u = average_uniqueness(out["t0"].to_list(), out["t1"].to_list(), grid)
    assert len(u) == len(cands) and all(0 < x <= 1 for x in u)
    folds = list(walk_forward_folds(out, test_span=dt.timedelta(minutes=20), purpose="development"))
    assert folds


def test_deterministic_and_passthrough_order():
    bars = make_bars([FLAT, (1.1000, 1.1025, 1.0985, 1.1000), FLAT, FLAT])
    cands = [cand(cid="b", extra={"x": 2}), cand(cid="a", extra={"x": 1})]
    s5 = make_s5(1, {3: (1.1000, 1.1022, 1.1000, 1.1022)})
    a, b = run(cands, bars, s5), run(cands, bars, s5)
    assert a.equals(b) and a["candidate_id"].to_list() == ["b", "a"] and a["x"].to_list() == [2, 1]


def test_bad_inputs_raise():
    bars = make_bars([FLAT] * 3)
    with pytest.raises(ValueError):
        run(cand(sl=1.1010), bars)  # long with SL above entry
    with pytest.raises(ValueError):
        run(cand(), bars, horizon=0)
    with pytest.raises(ValueError):
        run(cand(extra={"label": 1}), bars)  # clashing output column


# ---- time exit: decided at the horizon bar's close, filled at the NEXT bar's executable open ----------
FRI = dt.datetime(2020, 1, 10, 21, 50, tzinfo=UTC)


def _weekend_bars(spread):
    """bar0 decision, bar1 entry, bar2 horizon bar (Fri close), then a weekend gap, bar3 opens higher."""
    bars = make_bars([FLAT, FLAT, FLAT, (1.1008, 1.1010, 1.1006, 1.1008), FLAT], spread, start=FRI)
    gap = dt.timedelta(days=2)
    return bars.with_columns(
        pl.when(pl.col("ts_open") >= FRI + 3 * M5).then(pl.col("ts_open") + gap).otherwise(pl.col("ts_open")).alias("ts_open"),
        pl.when(pl.col("ts_close") >= FRI + 4 * M5).then(pl.col("ts_close") + gap).otherwise(pl.col("ts_close")).alias("ts_close"),
    )


def test_time_exit_fills_at_next_open_across_a_gap():
    spread = 0.0002
    bars = _weekend_bars(spread)
    known = FRI + M5
    for direction, sl, tp, px_open in ((1, 1.0990, 1.1020, 1.1008 - 0.0001), (-1, 1.1010, 1.0980, 1.1008 + 0.0001)):
        c = StrictCosts()
        r = one(run(cand(direction=direction, sl=sl, tp=tp, extra={"known_at": known}), bars, horizon=2, costs=c,
                    weekend_exit=False))
        assert (r["exit_reason"], r["censored"], r["bars_held"]) == ("time", False, 2)
        # long sells on the bid open, short buys on the ask open, plus market slippage (adverse)
        assert r["exit_price"] == pytest.approx(px_open - direction * 0.0001)
        assert r["t1"] == bars["ts_close"][3] and c.calls[-1] == (-direction, "market")
        assert r["mfe_R"] >= 0 and r["mae_R"] >= 0


def test_time_exit_without_a_next_bar_is_censored_never_filled_at_close():
    r = one(run(cand(), make_bars([FLAT, FLAT, FLAT]), horizon=2))  # horizon bar is the last bar
    assert (r["censored"], r["exit_reason"], r["ret_R"]) == (True, "censored_data_end", None)
    assert r["exit_price"] is None and r["t1"] == T0 + 3 * M5


def test_time_exit_mfe_mae_cover_held_bars_through_the_fill():
    mids = [FLAT, (1.1000, 1.1006, 1.0996, 1.1000), (1.1000, 1.1002, 1.0998, 1.1000), (1.1003, 1.1030, 1.0950, 1.1003)]
    r = one(run(cand(), make_bars(mids), horizon=2))
    assert r["exit_reason"] == "time" and r["exit_price"] == pytest.approx(1.1003)
    assert r["mfe_R"] == pytest.approx(0.6) and r["mae_R"] == pytest.approx(0.4)  # fill bar's range excluded


def test_matches_p22_engine_time_exit_across_weekend_gap():
    from tcn_alpha.backtest.broker import Order
    from tcn_alpha.backtest.engine import run_backtest

    class Hold:
        def __init__(self, order, bars_to_hold):
            self.order, self.n, self.k = order, bars_to_hold, 0

        def on_bar(self, b, broker):
            if self.k == 0:
                broker.submit(self.order)
            elif self.k == self.n and broker.positions():
                broker.close_position(broker.positions()[0].id)
            self.k += 1

    spread, horizon = 0.0002, 2
    bars = _weekend_bars(spread)
    for direction, sl, tp in ((1, 1.0990, 1.1020), (-1, 1.1010, 1.0980)):
        c1, c2 = StrictCosts(), StrictCosts()
        lab = one(run(cand(direction=direction, sl=sl, tp=tp, extra={"known_at": FRI + M5}), bars,
                      horizon=horizon, costs=c1, weekend_exit=False))
        res = run_backtest(bars, Hold(Order(side=direction, units=100_000, sl=sl, tp=tp), horizon),
                           cost_model=c2, close_at_end=False, purpose="development")
        tr = res.trades.row(0, named=True)
        assert tr["exit_reason"] == "close" and tr["exit_bar_close"] == lab["t1"]
        assert lab["exit_price"] == pytest.approx(tr["exit_price"], abs=1e-9)
        assert lab["entry_price"] == pytest.approx(tr["entry_price"], abs=1e-9)
        assert lab["ret_R"] == pytest.approx(tr["r_multiple"], abs=1e-9)


# ---- weekend exit (d-0c31(c)): closed at the last bar closing <= Friday 17:00 New York -------------------
def _wk(week_close_utc, mids, n_before, gap=dt.timedelta(days=2)):
    """Bars of 5m ending so that bar n_before-1 closes exactly at `week_close_utc`; later bars after `gap`."""
    start = week_close_utc - n_before * M5
    bars = make_bars(mids, 0.0002, start=start)
    return bars.with_columns(
        pl.when(pl.col("ts_open") >= week_close_utc).then(pl.col("ts_open") + gap).otherwise(pl.col("ts_open")).alias("ts_open"),
        pl.when(pl.col("ts_close") > week_close_utc).then(pl.col("ts_close") + gap).otherwise(pl.col("ts_close")).alias("ts_close"),
    ), start


LAST = (1.1002, 1.1004, 1.1000, 1.1004)  # final pre-close bar


def _wk_run(wc, direction, sl, tp, mids=None, n_before=4, **kw):
    mids = mids or [FLAT] * (n_before - 1) + [LAST, FLAT]
    bars, start = _wk(wc, mids, n_before)
    c = StrictCosts()
    r = one(run(cand(direction=direction, sl=sl, tp=tp, extra={"known_at": start + M5}), bars, horizon=50, costs=c, **kw))
    return r, bars, c


# Fri 2020-01-10 17:00 NY = 22:00 UTC (winter); Fri 2020-07-10 17:00 NY = 21:00 UTC (summer)
@pytest.mark.parametrize("wc", [
    dt.datetime(2020, 1, 10, 22, 0, tzinfo=UTC), dt.datetime(2020, 7, 10, 21, 0, tzinfo=UTC),
    dt.datetime(2020, 3, 13, 21, 0, tzinfo=UTC),   # US already on DST, EU not yet (mismatch week)
    dt.datetime(2020, 10, 30, 21, 0, tzinfo=UTC),  # EU back on standard, US still DST
    dt.datetime(2020, 11, 6, 22, 0, tzinfo=UTC),   # both standard
])
def test_weekend_exit_at_friday_ny_close_long_and_short(wc):
    for d, sl, tp, bid_ask in ((1, 1.0990, 1.1020, -1), (-1, 1.1010, 1.0980, 1)):
        r, bars, c = _wk_run(wc, d, sl, tp)
        assert (r["exit_reason"], r["label"], r["censored"]) == ("weekend", 0, False)
        assert r["t1"] == wc and r["bars_held"] == 3  # entry bar + 2 more (bars 1..3)
        # executable close: long sells bid close (mid - half spread), short buys ask close; + market slip adverse
        assert r["exit_price"] == pytest.approx(1.1004 + bid_ask * 0.0001 - d * 0.0001)
        assert c.calls == [(d, "market"), (-d, "market")]
        risk = (r["entry_price"] - sl) * d
        pnl = (r["exit_price"] - r["entry_price"]) * d - 2 * 1.0 / 100_000
        assert r["ret_R"] == pytest.approx(pnl / risk) and r["ret_pips"] == pytest.approx(pnl / 1e-4)
        assert r["mfe_R"] >= 0 and r["mae_R"] >= 0


def test_weekend_sl_on_final_bar_wins():
    wc = dt.datetime(2020, 1, 10, 22, 0, tzinfo=UTC)
    mids = [FLAT, FLAT, FLAT, (1.1002, 1.1004, 1.0985, 1.1000), FLAT]  # final bar's low pierces SL 1.0990
    r, _, _ = _wk_run(wc, 1, 1.0990, 1.1020, mids=mids)
    assert (r["exit_reason"], r["label"]) == ("sl", -1) and r["t1"] == wc


def test_weekend_wins_over_later_time_barrier_and_time_wins_when_first():
    wc = dt.datetime(2020, 1, 10, 22, 0, tzinfo=UTC)
    # horizon 2 bars from entry (bar1, bar2): decided at bar2's close, filled at bar3 open (before the close)
    bars, start = _wk(wc, [FLAT] * 5 + [LAST, FLAT], 6)
    t = one(run(cand(extra={"known_at": start + M5}), bars, horizon=2))
    assert t["exit_reason"] == "time" and t["t1"] == start + 4 * M5
    # horizon decision bar == the weekend bar: its fill would be after the weekend -> weekend wins
    w = one(run(cand(extra={"known_at": start + M5}), bars, horizon=5))
    assert w["exit_reason"] == "weekend" and w["t1"] == wc


def test_sunday_entry_closed_monday_unaffected():
    sun = dt.datetime(2020, 1, 12, 22, 0, tzinfo=UTC)  # Sunday 17:00 NY open
    bars = make_bars([FLAT, FLAT, FLAT, FLAT, FLAT, FLAT], 0.0, start=sun)
    r = one(run(cand(extra={"known_at": sun + M5}), bars, horizon=2))
    assert r["exit_reason"] == "time"
    assert r.items() == one(run(cand(extra={"known_at": sun + M5}), bars, horizon=2, weekend_exit=False)).items()


def test_mid_week_gap_is_not_a_weekend():
    wed = dt.datetime(2020, 1, 8, 12, 0, tzinfo=UTC)
    bars = make_bars([FLAT] * 6, 0.0, start=wed).with_columns(
        pl.when(pl.col("ts_open") >= wed + 3 * M5).then(pl.col("ts_open") + dt.timedelta(hours=20)).otherwise(pl.col("ts_open")).alias("ts_open"),
        pl.when(pl.col("ts_close") >= wed + 4 * M5).then(pl.col("ts_close") + dt.timedelta(hours=20)).otherwise(pl.col("ts_close")).alias("ts_close"))
    r = one(run(cand(extra={"known_at": wed + M5}), bars, horizon=4))
    assert r["exit_reason"] == "time"


def test_weekend_off_reproduces_old_behaviour_and_censors_without_data_past_close():
    wc = dt.datetime(2020, 1, 10, 22, 0, tzinfo=UTC)
    bars, start = _wk(wc, [FLAT] * 3 + [LAST, FLAT], 4)
    c = cand(extra={"known_at": start + M5})
    off = one(run(c, bars, horizon=3, weekend_exit=False))
    assert off["exit_reason"] == "time" and off["t1"] == wc + dt.timedelta(days=2, minutes=5)
    # data ends before the week close: nothing proves the weekend; normal censoring
    short = make_bars([FLAT] * 3, 0.0, start=wc - 4 * M5)
    cs = one(run(cand(extra={"known_at": wc - 3 * M5}), short, horizon=50))
    assert (cs["exit_reason"], cs["censored"]) == ("censored_data_end", True)


def test_weekend_exit_causality_entry_unchanged():
    wc = dt.datetime(2020, 1, 10, 22, 0, tzinfo=UTC)
    bars, start = _wk(wc, [FLAT] * 3 + [LAST, FLAT], 4)
    a = one(run(cand(extra={"known_at": start + M5}), bars, horizon=50))
    b = one(run(cand(extra={"known_at": start + M5}), bars.head(4), horizon=50))  # truncated at the close bar
    assert a["entry_price"] == b["entry_price"] and a["t0"] == b["t0"] and a["entry_ts"] == b["entry_ts"]
    assert (a["exit_reason"], b["exit_reason"]) == ("weekend", "weekend")


# ---- single-barrier fills mirror the P2.2 engine's first-touching S5 candle ---------------------------
class TimeCosts:
    """Slippage grows with the second-of-hour of `ts`, so a mis-timestamped fill is priced differently."""

    def slippage(self, ts, side, kind):
        return 1e-7 * (ts.minute * 60 + ts.second)

    def commission(self, units):
        return 0.0


def _slip_at(minute, second):
    return TimeCosts().slippage(T0.replace(minute=minute, second=second), 1, "stop")


# (direction, sl, tp), bar-2 mid OHLC touching exactly one barrier, S5 candle 5 (t = 10:25) opening through it
INTRA = {
    "long_sl": (1, 1.0990, 1.1020, (1.1000, 1.1000, 1.0980, 1.0985), (1.0985, 1.0985, 1.0980, 1.0983)),
    "long_tp": (1, 1.0990, 1.1020, (1.1000, 1.1030, 1.1000, 1.1028), (1.1025, 1.1030, 1.1025, 1.1028)),
    "short_sl": (-1, 1.1010, 1.0980, (1.1000, 1.1020, 1.1000, 1.1015), (1.1015, 1.1020, 1.1015, 1.1018)),
    "short_tp": (-1, 1.1010, 1.0980, (1.1000, 1.1000, 1.0970, 1.0972), (1.0975, 1.0975, 1.0970, 1.0972)),
}


def _intra(case, with_s5=True, spread=0.0):
    d, sl, tp, bar, c5 = INTRA[case]
    bars = make_bars([FLAT, FLAT, bar, FLAT], spread=spread)
    s5 = make_s5(2, {5: c5}, spread=spread) if with_s5 else None
    return d, sl, tp, bars, s5, c5


@pytest.mark.parametrize("case,label", [("long_sl", -1), ("short_sl", -1), ("long_tp", 1), ("short_tp", 1)])
def test_single_barrier_fills_at_first_touching_s5_open_and_prices_slippage_at_its_ts(case, label):
    d, sl, tp, bars, s5, c5 = _intra(case)
    r = one(run(cand(direction=d, sl=sl, tp=tp), bars, s5, costs=TimeCosts()))
    assert (r["label"], r["tie_rule"]) == (label, "none")
    slip = _slip_at(10, 25)  # S5 candle 5 of bar 2; the bar open (10:00) would price 6e-5 instead
    assert slip != pytest.approx(_slip_at(10, 0))
    assert r["exit_price"] == pytest.approx(c5[0] - d * slip, abs=1e-12)


@pytest.mark.parametrize("case", list(INTRA))
def test_single_barrier_without_s5_fills_at_level_priced_at_bar_close(case):
    d, sl, tp, bars, _, _ = _intra(case)
    for s5 in (None, make_s5(9, {})):
        r = one(run(cand(direction=d, sl=sl, tp=tp), bars, s5, costs=TimeCosts()))
        lvl = sl if "sl" in case else tp
        assert r["exit_price"] == pytest.approx(lvl - d * _slip_at(15, 0), abs=1e-12)  # engine: ts_close
        assert r["tie_rule"] == "none"


@pytest.mark.parametrize("case", list(INTRA))
@pytest.mark.parametrize("with_s5", [True, False])
def test_label_matches_engine_on_intrabar_s5_gap_fills(case, with_s5):
    from tcn_alpha.research import baselines as bl

    d, sl, tp, bars, s5, _ = _intra(case, with_s5, spread=0.0002)
    cfg = bl.BaselineConfig(horizon=5)
    c = pl.DataFrame([cand(direction=d, sl=sl, tp=tp)]).with_columns(pl.col("known_at").dt.cast_time_unit("us"))
    lab = bl.label_set(c, bars, s5, cfg, TimeCosts())
    rep = bl.check_label_engine(lab, bars, s5, cfg, TimeCosts())
    assert rep.n_barrier == 1 and rep.max_abs_dR_barrier < 1e-6
