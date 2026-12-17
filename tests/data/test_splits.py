import datetime as dt
import logging

import polars as pl
import pytest

from tcn_alpha.data import splits
from tcn_alpha.data.splits import HoldoutViolation, SplitConfig, guard, load_bars, unseal

UTC = dt.timezone.utc


def u(*a):
    return dt.datetime(*a, tzinfo=UTC)


# synthetic split, independent of the PENDING Q2 constant
S = SplitConfig(u(2000, 1, 1), u(2003, 1, 1), u(2003, 1, 1), u(2005, 1, 1), u(2005, 1, 1))


def frame(*times):
    return pl.DataFrame({"ts_close": list(times)}).with_columns(pl.col("ts_close").cast(pl.Datetime("us", "UTC")))


def test_config_validation():
    with pytest.raises(ValueError):
        SplitConfig(u(2000, 1, 1), u(2004, 1, 1), u(2003, 1, 1), u(2005, 1, 1), u(2005, 1, 1))
    with pytest.raises(ValueError):
        SplitConfig(dt.datetime(2000, 1, 1), u(2003, 1, 1), u(2003, 1, 1), u(2005, 1, 1), u(2005, 1, 1))


def test_default_split_is_valid():
    assert splits.SPLIT.sealed_start > splits.SPLIT.val_start > splits.SPLIT.dev_start


def test_guard_allows_non_sealed_and_blocks_sealed():
    df = frame(u(2004, 12, 31, 23))
    assert guard(df, "validation", instrument="EUR_USD", split=S) is df
    with pytest.raises(HoldoutViolation):
        guard(frame(u(2005, 1, 1)), "validation", instrument="EUR_USD", split=S)
    with pytest.raises(HoldoutViolation):
        guard((u(2004, 1, 1), u(2006, 1, 1)), "validation", instrument="EUR_USD", split=S)


def test_guard_boundary_is_half_open():
    guard((u(2004, 1, 1), u(2004, 12, 31, 23, 59, 59)), "validation", instrument="EUR_USD", split=S)
    with pytest.raises(HoldoutViolation):
        guard((u(2004, 1, 1), u(2005, 1, 1)), "validation", instrument="EUR_USD", split=S)


def test_interval_end_crossing_into_sealed_is_blocked():
    df = pl.DataFrame({"t0": [u(2004, 12, 30)], "t1": [u(2005, 1, 2)]})
    guard(df, "validation", instrument="EUR_USD", split=S, time_cols=("t0",))
    with pytest.raises(HoldoutViolation):
        guard(df, "validation", instrument="EUR_USD", split=S, time_cols=("t0", "t1"))


def test_token_unseals_and_is_logged(caplog):
    n = len(splits.UNSEAL_LOG)
    with caplog.at_level(logging.WARNING, logger="tcn_alpha.splits"):
        tok = unseal("final holdout test", S)
    assert len(splits.UNSEAL_LOG) == n + 1 and "final holdout test" in caplog.text
    guard(frame(u(2006, 1, 1)), "holdout", instrument="EUR_USD", token=tok, split=S)
    with pytest.raises(ValueError):
        unseal("  ", S)


def test_token_for_other_config_rejected():
    other = SplitConfig(u(2000, 1, 1), u(2003, 1, 1), u(2003, 1, 1), u(2004, 1, 1), u(2004, 1, 1))
    with pytest.raises(HoldoutViolation):
        guard(frame(u(2006, 1, 1)), "holdout", instrument="EUR_USD", token=unseal("x", other), split=S)


def test_instrument_rules():
    df = frame(u(2001, 1, 1))
    guard(df, "pretrain", instrument="GBP_USD", split=S)
    guard(df, "pretrain", instrument="USD_JPY", split=S)
    for purpose in ("evaluation", "development", "validation"):
        with pytest.raises(HoldoutViolation):
            guard(df, purpose, instrument="GBP_USD", split=S)
    with pytest.raises(HoldoutViolation):
        guard(df, "evaluation", split=S)  # instrument required
    with pytest.raises(HoldoutViolation):
        guard(df, "pretrain", instrument="XAU_USD", split=S)
    with pytest.raises(HoldoutViolation):
        guard(df, "bogus", instrument="EUR_USD", split=S)


def test_empty_frame_passes():
    guard(frame(), "development", instrument="EUR_USD", split=S)


def write_bars(root, inst, year, times):
    p = splits.bars.bars_path(root, inst, "H1", year)
    p.parent.mkdir(parents=True, exist_ok=True)
    frame(*times).write_parquet(p)


def test_load_bars_filters_and_defaults_exclude_sealed(tmp_path):
    write_bars(tmp_path, "EUR_USD", 2004, [u(2004, 5, 1), u(2004, 12, 31, 23)])
    write_bars(tmp_path, "EUR_USD", 2005, [u(2005, 1, 1, 1)])
    out = load_bars("EUR_USD", "H1", u(2004, 1, 1), None, "validation", split=S, root=tmp_path)
    assert out["ts_close"].len() == 2
    with pytest.raises(HoldoutViolation):
        load_bars("EUR_USD", "H1", u(2004, 1, 1), u(2006, 1, 1), "validation", split=S, root=tmp_path)
    tok = unseal("test", S)
    out = load_bars("EUR_USD", "H1", u(2004, 1, 1), None, "holdout", token=tok, split=S, root=tmp_path)
    assert out["ts_close"].len() == 3


def test_load_bars_missing_files_gives_empty(tmp_path):
    out = load_bars("EUR_USD", "H1", u(2001, 1, 1), u(2002, 1, 1), "development", split=S, root=tmp_path)
    assert out.height == 0


def test_split_matches_user_decision_d_cd2c():
    assert (splits.SPLIT.dev_start.year, splits.SPLIT.val_start, splits.SPLIT.sealed_start) == (
        2010,
        u(2022, 1, 1),
        u(2024, 1, 1),
    )
    assert splits.SPLIT.dev_end == u(2022, 1, 1) and splits.SPLIT.val_end == u(2024, 1, 1)


def test_holdout_can_be_unsealed_only_once_per_ledger(tmp_path):
    ledger = tmp_path / "unseal_ledger.jsonl"
    unseal("final holdout test", S, ledger=ledger)
    with pytest.raises(HoldoutViolation, match="only once"):
        unseal("second look", S, ledger=ledger)
    assert len(ledger.read_text().splitlines()) == 1


def test_real_split_unseal_defaults_to_persistent_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(splits, "default_ledger_path", lambda: tmp_path / "l.jsonl")
    unseal("go/no-go", splits.SPLIT)
    with pytest.raises(HoldoutViolation):
        unseal("again", splits.SPLIT)


def test_purpose_ranges_are_enforced_by_guard():
    dev, val, sealed = frame(u(2002, 12, 31, 23)), frame(u(2003, 1, 1, 1)), frame(u(2005, 1, 1, 1))
    tok = unseal("range test", S)
    guard(dev, "development", instrument="EUR_USD", split=S)
    guard(val, "validation", instrument="EUR_USD", split=S)
    for purpose, bad in (("development", val), ("validation", dev), ("development", sealed), ("validation", sealed)):
        with pytest.raises(HoldoutViolation, match="outside the"):
            guard(bad, purpose, instrument="EUR_USD", split=S)
        with pytest.raises(HoldoutViolation, match="outside the"):  # a token never widens dev/validation
            guard(bad, purpose, instrument="EUR_USD", token=tok, split=S)
    with pytest.raises(HoldoutViolation):  # closed-range end exactly at the boundary is the next split
        guard((u(2002, 1, 1), u(2003, 1, 1)), "development", instrument="EUR_USD", split=S)
    with pytest.raises(HoldoutViolation):
        guard((u(1999, 12, 31), u(2001, 1, 1)), "development", instrument="EUR_USD", split=S)
    guard(dev, "pretrain", instrument="GBP_USD", split=S)  # pretrain keeps its old (non-sealed) definition
    guard(val, "pretrain", instrument="GBP_USD", split=S)


def test_default_split_purpose_ranges():
    guard((u(2010, 1, 1), u(2021, 12, 31, 23)), "development", instrument="EUR_USD")
    guard((u(2022, 1, 1), u(2023, 12, 31, 23)), "validation", instrument="EUR_USD")
    for purpose, rng in (("development", (u(2021, 12, 31), u(2022, 1, 1))), ("development", (u(2009, 12, 31), u(2010, 6, 1))),
                         ("validation", (u(2021, 12, 31), u(2022, 6, 1))), ("validation", (u(2023, 6, 1), u(2024, 1, 1)))):
        with pytest.raises(HoldoutViolation):
            guard(rng, purpose, instrument="EUR_USD")


@pytest.fixture
def opened(monkeypatch):
    seen = []
    real = splits._read_year
    monkeypatch.setattr(splits, "_read_year", lambda p: seen.append(int(p.stem)) or real(p))
    return seen


def fill(root, inst="EUR_USD"):
    """Year files as bars.build_year writes them: file Y holds [Y-01-01, (Y+1)-01-01) by ts_close."""
    write_bars(root, inst, 2002, [u(2002, 6, 1)])
    write_bars(root, inst, 2003, [u(2003, 1, 1), u(2003, 1, 1, 1)])  # Jan 1 00:00 bar lives in its own year
    write_bars(root, inst, 2004, [u(2004, 1, 1), u(2004, 6, 1)])
    write_bars(root, inst, 2005, [u(2005, 1, 1), u(2005, 3, 1)])  # sealed, incl. the boundary bar


def test_load_bars_never_opens_a_sealed_only_file(tmp_path, opened):
    fill(tmp_path)
    out = load_bars("EUR_USD", "H1", u(2004, 1, 1, 0, 0, 1), u(2005, 1, 1), "validation", split=S, root=tmp_path)
    assert opened == [2004] and out["ts_close"].to_list() == [u(2004, 6, 1)]  # no 2005 file: it holds only sealed rows
    opened.clear()
    load_bars("EUR_USD", "H1", u(2004, 1, 1), None, "validation", split=S, root=tmp_path)
    assert opened == [2004]
    opened.clear()
    with pytest.raises(HoldoutViolation):
        load_bars("EUR_USD", "H1", u(2004, 1, 1), u(2006, 1, 1), "validation", split=S, root=tmp_path)
    assert opened == []  # refused before any file is opened


def test_load_bars_jan1_boundary_bar_is_not_lost(tmp_path, opened):
    fill(tmp_path)
    # validation starts exactly 2003-01-01 00:00: that bar is in the 2003 file; no previous-year open
    out = load_bars("EUR_USD", "H1", u(2003, 1, 1), u(2004, 1, 1) + dt.timedelta(microseconds=1), "validation", split=S, root=tmp_path)
    assert opened == [2003, 2004]
    assert out["ts_close"].to_list() == [u(2003, 1, 1), u(2003, 1, 1, 1), u(2004, 1, 1)]
    opened.clear()
    # development [.., 2003-01-01) excludes the boundary bar and opens only 2002
    out = load_bars("EUR_USD", "H1", u(2002, 1, 1), u(2003, 1, 1), "development", split=S, root=tmp_path)
    assert out["ts_close"].to_list() == [u(2002, 6, 1)] and opened == [2002]
    opened.clear()
    load_bars("EUR_USD", "H1", u(2003, 1, 1, 1), u(2003, 1, 2), "validation", split=S, root=tmp_path)
    assert opened == [2003]


def test_load_bars_holdout_with_token_reads_sealed_boundary(tmp_path, opened):
    fill(tmp_path)
    tok = unseal("boundary", S)
    out = load_bars("EUR_USD", "H1", u(2005, 1, 1), None, "holdout", token=tok, split=S, root=tmp_path)
    assert opened == [2005]
    assert out["ts_close"].to_list() == [u(2005, 1, 1), u(2005, 3, 1)]


def test_load_bars_development_refuses_validation_years(tmp_path, opened):
    fill(tmp_path)
    with pytest.raises(HoldoutViolation, match="outside the development"):
        load_bars("EUR_USD", "H1", u(2002, 1, 1), u(2004, 1, 1), "development", split=S, root=tmp_path)
    assert opened == []
