import datetime as dt

import polars as pl
import pytest

from tcn_alpha.data import candles, spreads, splits

UTC = dt.timezone.utc


def s5(rows):
    """rows: (utc datetime, spread in pips) for EUR_USD."""
    df = pl.DataFrame({
        "ts": [t for t, _ in rows],
        **{f"bid_{k}": [1.1] * len(rows) for k in "ohlc"},
        **{f"ask_{k}": [1.1 + s * 1e-4 for _, s in rows] for k in "ohlc"},
        "volume": [1] * len(rows),
    }).with_columns(pl.col("ts").cast(pl.Datetime("us", "UTC")))
    return candles.with_flags(df)


def test_exact_quantiles_from_counts():
    hist = pl.DataFrame({"regime": ["winter"] * 3, "utc_minute": [0] * 3,
                         "spread_pips": [0.9, 1.2, 3.0], "n": [8, 1, 1]})
    row = spreads.from_counts(hist).row(0, named=True)
    assert (row["n"], row["median"], row["p90"], row["p99"]) == (10, 0.9, 1.2, 3.0)
    assert row["mean"] == pytest.approx(1.14)


def test_histograms_sum_across_years():
    h = pl.DataFrame({"regime": ["winter"] * 2, "utc_minute": [5, 5], "spread_pips": [1.0, 1.0], "n": [3, 4]})
    assert spreads.from_counts(h)["n"].item() == 7


def test_build_profile_regimes_and_minutes(tmp_path, monkeypatch):
    winter = dt.datetime(2015, 1, 7, 12, 0, tzinfo=UTC)   # Wednesday
    summer = dt.datetime(2015, 7, 8, 12, 0, tzinfo=UTC)
    rows = [(winter + dt.timedelta(seconds=5 * i), 0.9) for i in range(12)]
    rows += [(summer + dt.timedelta(seconds=5 * i), 1.5) for i in range(12)]
    rows += [(dt.datetime(2015, 1, 10, 12, tzinfo=UTC), 9.9)]  # Saturday: off-session, excluded
    data = s5(rows)
    monkeypatch.setattr(spreads.candles, "load", lambda root, inst, g, lo, hi: data.filter(
        (pl.col("ts").dt.date() >= lo) & (pl.col("ts").dt.date() < hi)))
    prof = spreads.build_profile(tmp_path, "EUR_USD", dt.datetime(2015, 1, 1, tzinfo=UTC), dt.datetime(2016, 1, 1, tzinfo=UTC))
    got = {(r["regime"], r["utc_minute"]): r["median"] for r in prof.iter_rows(named=True)}
    assert got == {("winter", 720): 0.9, ("summer", 720): 1.5}
    assert spreads.profile_path(tmp_path, "EUR_USD", dt.datetime(2015, 1, 1, tzinfo=UTC), dt.datetime(2016, 1, 1, tzinfo=UTC)).exists()


def test_default_range_is_development_only_and_sealed_is_refused(tmp_path):
    assert spreads.build_profile.__defaults__[:2] == (splits.SPLIT.dev_start, splits.SPLIT.dev_end)
    with pytest.raises(splits.HoldoutViolation):
        spreads.build_profile(tmp_path, "EUR_USD", dt.datetime(2023, 1, 1, tzinfo=UTC), dt.datetime(2025, 1, 1, tzinfo=UTC))


def test_spread_at_uses_regime_and_minute_preserving_order():
    prof = pl.DataFrame({"regime": ["winter", "summer"], "utc_minute": [720, 720], "median": [0.9, 1.5]})
    ts = pl.Series([dt.datetime(2015, 7, 8, 12, 0, 30, tzinfo=UTC), dt.datetime(2015, 1, 7, 12, 0, 10, tzinfo=UTC),
                    dt.datetime(2015, 1, 7, 13, 0, tzinfo=UTC)]).cast(pl.Datetime("us", "UTC"))
    assert spreads.spread_at(ts, prof).to_list() == [1.5, 0.9, None]
