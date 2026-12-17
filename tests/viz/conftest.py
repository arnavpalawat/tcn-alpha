import datetime as dt

import polars as pl
import pytest

UTC = dt.timezone.utc
T0 = dt.datetime(2026, 3, 9, 0, 0, tzinfo=UTC)  # Monday


def make_bars(n=48, step_min=15, t0=T0):
    """Synthetic bars in the real bars.py schema, labelled by ts_close."""
    rows = []
    for i in range(n):
        close = t0 + dt.timedelta(minutes=step_min * (i + 1))
        m = 1.10 + 0.0004 * i + (0.0006 if i % 3 == 0 else -0.0002)
        h, lo = m + 0.0005, m - 0.0005
        spr = 0.00012
        row = {"ts_close": close, "ts_open": close - dt.timedelta(minutes=step_min),
               "mid_o": m - 0.0001, "mid_h": h, "mid_l": lo, "mid_c": m + 0.0001}
        for s, sign in (("bid", -1), ("ask", 1)):
            row |= {f"{s}_o": row["mid_o"] + sign * spr / 2, f"{s}_h": h + sign * spr / 2,
                    f"{s}_l": lo + sign * spr / 2, f"{s}_c": row["mid_c"] + sign * spr / 2}
        row |= {"spread_o": spr, "spread_c": spr, "spread_mean": spr * (1 + (i % 5) / 5), "spread_max": spr * 2,
                "volume": 10, "n_s5": 180, "has_flagged": False}
        rows.append(row)
    df = pl.DataFrame(rows)
    return df.with_columns(pl.col("ts_close", "ts_open").cast(pl.Datetime("us", "UTC")))


def make_events(bars):
    c = bars["ts_close"].to_list()
    rows = [
        # swing high: anchor 3 bars before it is known (lag n=3)
        dict(event_id="sw1", type="swing_high", direction=1, tf="M15", known_at=c[10], anchor_at=c[7],
             price=1.1050, top=None, bottom=None, attrs={"n": 3}, state={}),
        # liquidity level that is swept later
        dict(event_id="lv1", type="pdh", direction=1, tf="M15", known_at=c[5], anchor_at=c[5],
             price=1.1100, top=None, bottom=None, attrs={"src": "prev day"}, state={"swept_at": c[30]}),
        # FVG zone, still open
        dict(event_id="fvg1", type="fvg", direction=-1, tf="M15", known_at=c[15], anchor_at=c[13],
             price=None, top=1.1080, bottom=1.1060, attrs={"size_atr": 0.8}, state={"status": "open"}),
        # FVG mitigated
        dict(event_id="fvg2", type="fvg", direction=1, tf="M15", known_at=c[20], anchor_at=c[18],
             price=None, top=1.1120, bottom=1.1100, attrs={}, state={"mitigated_at": c[35]}),
    ]
    schema = {"event_id": pl.String, "type": pl.String, "direction": pl.Int8, "tf": pl.String,
              "known_at": pl.Datetime("us", "UTC"), "anchor_at": pl.Datetime("us", "UTC"),
              "price": pl.Float64, "top": pl.Float64, "bottom": pl.Float64,
              "attrs": pl.Object, "state": pl.Object}
    return pl.DataFrame(rows, schema=schema)


@pytest.fixture
def bars():
    return make_bars()


@pytest.fixture
def events(bars):
    return make_events(bars)
