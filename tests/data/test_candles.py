import datetime as dt
import json

import polars as pl

from tcn_alpha.data import candles, raw

T0 = 1262563200  # 2010-01-04 00:00 UTC


def c(t, bid=(1.0, 1.2, 0.9, 1.1), ask=None, complete=True, vol=3):
    ask = ask or tuple(x + 0.0001 for x in bid)
    q = lambda v: dict(zip("ohlc", (f"{x:.5f}" for x in v)))  # noqa: E731
    return {"complete": complete, "volume": vol, "time": f"{t}.000000000", "bid": q(bid), "ask": q(ask)}


def doc(windows):
    return {"windows": [{"from": f, "to": t, "body": json.dumps({"candles": cs})} for f, t, cs in windows]}


def test_decode_types_order_and_exclusions():
    d = doc([
        (T0, T0 + 10, [c(T0 + 5), c(T0), c(T0 + 10), c(T0 + 5, complete=False)]),  # out-of-window, incomplete
        (T0 + 10, T0 + 20, [c(T0 + 10)]),
    ])
    df = candles.decode_day(d)
    assert df.schema["ts"] == pl.Datetime("us", "UTC")
    # sorted; incomplete T0+5 copy dropped; T0+10 kept once (from the window that owns it)
    assert df["ts"].dt.epoch("s").to_list() == [T0, T0 + 5, T0 + 10]
    assert df["bid_c"].to_list() == [1.1, 1.1, 1.1]
    assert df["volume"].dtype == pl.Int64


def test_flags():
    d = doc([(T0, T0 + 100, [
        c(T0),
        c(T0 + 5, bid=(1.0, 0.95, 0.9, 1.1)),                        # high below close
        c(T0 + 10, bid=(1.0, 1.2, 0.9, 1.1), ask=(0.99, 1.2, 0.9, 1.1)),  # ask < bid at open
    ])])
    df = candles.decode_day(d)
    assert df["bad_ohlc"].to_list() == [False, True, False]
    assert df["crossed"].to_list() == [False, False, True]


def test_empty_day_has_schema():
    df = candles.decode_day(doc([(T0, T0 + 10, [])]))
    assert df.height == 0 and set(candles.SCHEMA) <= set(df.columns)


def test_build_month_and_load(tmp_path):
    day = dt.date(2010, 1, 4)
    data_path, meta_path = raw.day_paths(tmp_path, "EUR_USD", "S5", day)
    d = doc([(T0, T0 + 86400, [c(T0), c(T0 + 3600)])])
    blob = raw.gzip.compress(json.dumps(d).encode())
    data_path.parent.mkdir(parents=True)
    data_path.write_bytes(blob)
    meta_path.write_text(json.dumps({"sha256": raw.hashlib.sha256(blob).hexdigest(), "candles": 2}))

    df, manifest = candles.build_month(tmp_path, "EUR_USD", "S5", 2010, 1)
    assert manifest["rows"] == 2 and day.isoformat() in manifest["raw_sha256"]
    assert len(manifest["missing_raw_days"]) == 30
    out = candles.load(tmp_path, "EUR_USD", "S5", day, day + dt.timedelta(days=1))
    assert out.equals(df)
    assert candles.load(tmp_path, "EUR_USD", "S5", dt.date(2010, 1, 5), dt.date(2010, 1, 6)).height == 0
