import datetime as dt
import math
import random

import polars as pl
import pytest

from tcn_alpha.data import bars as bars_mod
from tcn_alpha.smc.core import run_detector
from tcn_alpha.smc.htf import HTFAlignment, htf_bounds
from tcn_alpha.smc.structure import MarketStructure
from tcn_alpha.smc.testing import UTC, assert_detector_contract, make_bars, random_bars

MIN = dt.timedelta(minutes=5)


def mk(n_int=2, n_ext=40, htfs=("H1", "H4")):
    return lambda: HTFAlignment("M5", htfs, n_int=n_int, n_ext=n_ext)


def ohlc_of(b):
    return list(zip(b["mid_o"], b["mid_h"], b["mid_l"], b["mid_c"]))


def same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


# ------------------------------------------------------------------ contract
def test_contract_t1_t4_t5():
    assert_detector_contract(mk(), random_bars(1800, seed=3))


# ------------------------------------------------------------------ T2
def _wild(ohlc, start, seed):
    rng = random.Random(seed)
    out = list(ohlc)
    for i in range(start, len(out)):
        c = 1.10 + rng.uniform(-0.05, 0.05)
        out[i] = (c, c + rng.uniform(0, 0.03), c - rng.uniform(0, 0.03), c + rng.uniform(-0.02, 0.02))
        o, h, l, cl = out[i]
        out[i] = (o, max(o, h, cl), min(o, l, cl), cl)
    return out


@pytest.mark.parametrize("htf,cut_ts", [("H1", dt.datetime(2024, 1, 3, 10, 30, tzinfo=UTC)),
                                        ("H4", dt.datetime(2024, 1, 3, 11, 20, tzinfo=UTC))])
def test_t2_forming_htf_bar_cannot_change_earlier_rows(htf, cut_ts):
    base = random_bars(1200, seed=11)
    ohlc = ohlc_of(base)
    cut = base["ts_close"].to_list().index(cut_ts)
    _, bucket_close = htf_bounds(htf, cut_ts - MIN)
    assert cut_ts < bucket_close  # the cut is inside a forming bar
    a = run_detector(mk()(), make_bars(ohlc))
    # (1) perturb everything after the cut (remaining forming-bucket bars and later bars)
    b = run_detector(mk()(), make_bars(_wild(ohlc, cut + 1, 1)))
    for i in range(cut + 1):
        assert all(same(a.steps[i].features[k], v) for k, v in b.steps[i].features.items()), i
        assert a.steps[i].events == b.steps[i].events
    # (2) perturb only the REST of the forming bucket: HTF-derived features stay identical up to its close
    end = base["ts_close"].to_list().index(bucket_close)
    c = run_detector(mk()(), make_bars(_wild(ohlc[: end], cut + 1, 2) + ohlc[end:]))
    for i in range(end):  # rows strictly before the closing bar
        for k, v in a.steps[i].features.items():
            if k.startswith(f"htf_{htf}_") and not k.endswith(("aligned_last_ltf_break", "ltf_state_agree")):
                assert same(v, c.steps[i].features[k]), (i, k)
        assert a.steps[i].events == c.steps[i].events


# ------------------------------------------------------------------ aggregation vs bars.make_bars
def _s5(segments, seed):
    """segments: [(start, hours)] of continuous S5 candles; the gaps between them are never filled."""
    rng = random.Random(seed)
    ts = [st + dt.timedelta(seconds=5 * i) for st, hours in segments for i in range(hours * 720)]
    p, rows = 1.1, []
    for t in ts:
        o = p
        c = o + rng.gauss(0, 0.00003)
        h, l = max(o, c) + rng.random() * 2e-5, min(o, c) - rng.random() * 2e-5
        r = {"ts": t, "volume": 1, "bad_ohlc": False, "crossed": False}
        for side, d in (("bid", -1e-5), ("ask", 1e-5)):
            r |= {f"{side}_o": o + d, f"{side}_h": h + d, f"{side}_l": l + d, f"{side}_c": c + d}
        rows.append(r)
        p = c
    return pl.DataFrame(rows).with_columns(pl.col("ts").cast(pl.Datetime("us", "UTC")))


# Friday session, then the Sunday re-open after the NY clock change (no data inside the ambiguous 01:00 NY hour:
# the FX market is closed then, and bars.bucket cannot localize it, see report).
DST = [(dt.datetime(2024, 3, 8, 12, 0, tzinfo=UTC), dt.datetime(2024, 3, 10, 22, 0, tzinfo=UTC)),   # spring forward
       (dt.datetime(2024, 11, 1, 12, 0, tzinfo=UTC), dt.datetime(2024, 11, 3, 22, 0, tzinfo=UTC))]  # fall back


@pytest.mark.parametrize("fri,sun", DST)
def test_aggregation_matches_bars_make_bars_across_dst(fri, sun):
    s5 = _s5([(fri, 8), (sun, 30)], 5)
    m5 = bars_mod.make_bars(s5, "M5")
    det = HTFAlignment("M5", ("H1", "H4"))
    run_detector(det, m5)
    for h in ("H1", "H4"):
        ref = {r["ts_close"]: r for r in bars_mod.make_bars(s5, h).iter_rows(named=True)}
        got = det.completed(h)
        assert len(got) >= 10
        assert len({g["ts_close"] for g in got}) == len(got)
        for g in got:
            r = ref[g["ts_close"]]
            assert g["ts_open"] == r["ts_open"] and g["completed_at"] >= g["ts_close"]
            for k in ("mid_o", "mid_h", "mid_l", "mid_c", "bid_h", "ask_l", "volume", "n_s5"):
                assert g[k] == pytest.approx(r[k]), (h, g["ts_close"], k)
    parities = {g["ts_close"].hour % 2 for g in det.completed("H4")}
    assert parities == {0, 1}  # H4 closes sit on odd UTC hours in EDT and even ones in EST: both offsets occur


# ------------------------------------------------------------------ hand-built HTF trend
W = 0.0001


def zig(turns, step=0.001):
    rows, p = [], turns[0]
    for t in turns[1:]:
        for _ in range(round(abs(t - p) / step)):
            p += step if t > p else -step
            rows.append((p, p + W, p - W, p))  # o=h-w..: (close used as open too), h, l, c
    return rows


def h1_to_m5(h1_rows):
    """Each H1 (c, h, l, c) -> 12 M5 bars whose aggregate is exactly that H1 bar."""
    out = []
    for o, h, l, c in h1_rows:
        out += [(o, o, o, o), (o, h, o, o), (o, o, l, l)] + [(c, c, c, c)] * 9
    return out


UP = [1.100, 1.110, 1.105, 1.118, 1.112, 1.125, 1.100]


def test_htf_state_flips_at_completion_bar_never_before():
    h1 = zig(UP)
    ref = run_detector(MarketStructure("H1", n_int=2, n_ext=40), make_bars(h1, minutes=60, start=dt.datetime(2024, 1, 2, 1, 0, tzinfo=UTC)))
    ref_ev = [e for s in ref.steps for e in s.events if e.attrs["scale"] == "int"]
    assert len(ref_ev) >= 3
    m5 = make_bars(h1_to_m5(h1))
    res = run_detector(HTFAlignment("M5", ("H1",), n_int=2, n_ext=40), m5)
    got = [e for s in res.steps for e in s.events if e.attrs["scale"] == "int"]
    assert [(e.type, e.direction, e.price) for e in got] == [(e.type, e.direction, e.price) for e in ref_ev]
    ts = m5["ts_close"].to_list()
    for g, r in zip(got, ref_ev):
        assert g.tf == "H1" and g.event_id.startswith("htf:") and not g.attrs["late"]
        assert g.known_at == r.known_at == dt.datetime.fromisoformat(g.attrs["htf_close"])  # on time: LTF close == HTF close
        i = ts.index(g.known_at)
        assert res.features["htf_H1_int_state"][i] == g.direction  # flips AT the completion bar
        assert res.features["htf_H1_int_state"][i - 1] != g.direction if g.attrs["state_before"] != g.direction else True
        assert res.features["htf_H1_int_bars_since_change"][i] == 0 if g.attrs["state_before"] != g.direction else True
    first = got[0]
    i0 = ts.index(first.known_at)
    assert all(res.features["htf_H1_int_state"][j] == 0 for j in range(i0))  # constant 0 through every forming bar before
    assert res.features["htf_H1_bars_since_close"][i0] == 0 and res.features["htf_H1_bars_since_close"][i0 + 5] == 5
    assert all(not s.events for s in res.steps[:i0])


def test_alignment_features_signs():
    h1 = zig(UP)
    m5 = make_bars(h1_to_m5(h1))
    res = run_detector(HTFAlignment("M5", ("H1",), n_int=2, n_ext=40), m5)
    f = res.features
    for i in range(m5.height):
        hs, last = f["htf_H1_int_state"][i], f["htf_H1_aligned_last_ltf_break"][i]
        assert last in (-1, 0, 1) and f["htf_H1_ltf_state_agree"][i] in (-1, 0, 1)
        if hs == 0:
            assert last == 0 and f["htf_H1_ltf_state_agree"][i] == 0
    assert any(v == 1 for v in f["htf_H1_aligned_last_ltf_break"]) and any(v == -1 for v in f["htf_H1_aligned_last_ltf_break"])


# ------------------------------------------------------------------ gap
def test_missing_closing_ltf_bar_completes_at_next_bucket_first_bar():
    h1 = zig(UP)
    m5 = make_bars(h1_to_m5(h1))
    clean = run_detector(HTFAlignment("M5", ("H1",), n_int=2, n_ext=40), m5)
    first = next(e for s in clean.steps for e in s.events)
    close = first.known_at
    gapped = m5.filter(pl.col("ts_close") != close)
    # make the next bucket's first bar wild: it must not leak into the completed bar
    nxt = close + MIN
    gapped = gapped.with_columns(pl.when(pl.col("ts_close") == nxt).then(9.0).otherwise(pl.col("mid_h")).alias("mid_h"))
    det = HTFAlignment("M5", ("H1",), n_int=2, n_ext=40)
    res = run_detector(det, gapped)
    done = next(c for c in det.completed("H1") if c["ts_close"] == close)
    assert done["late"] and done["completed_at"] == nxt and done["mid_h"] < 2.0
    ev = next(e for s in res.steps for e in s.events)
    assert ev.known_at == nxt and ev.attrs["late"] and ev.known_at > dt.datetime.fromisoformat(ev.attrs["htf_close"])
    ts = gapped["ts_close"].to_list()
    assert all(res.features["htf_H1_int_state"][j] == 0 for j in range(ts.index(nxt)))
    assert res.features["htf_H1_int_state"][ts.index(nxt)] == first.direction
