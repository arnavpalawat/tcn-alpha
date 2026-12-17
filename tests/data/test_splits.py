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
    assert guard(df, "development", instrument="EUR_USD", split=S) is df
    with pytest.raises(HoldoutViolation):
        guard(frame(u(2005, 1, 1)), "development", instrument="EUR_USD", split=S)
    with pytest.raises(HoldoutViolation):
        guard((u(2004, 1, 1), u(2006, 1, 1)), "validation", instrument="EUR_USD", split=S)


def test_guard_boundary_is_half_open():
    guard((u(2004, 1, 1), u(2004, 12, 31, 23, 59, 59)), "validation", instrument="EUR_USD", split=S)
    with pytest.raises(HoldoutViolation):
        guard((u(2004, 1, 1), u(2005, 1, 1)), "validation", instrument="EUR_USD", split=S)


def test_interval_end_crossing_into_sealed_is_blocked():
    df = pl.DataFrame({"t0": [u(2004, 12, 30)], "t1": [u(2005, 1, 2)]})
    guard(df, "development", instrument="EUR_USD", split=S, time_cols=("t0",))
    with pytest.raises(HoldoutViolation):
        guard(df, "development", instrument="EUR_USD", split=S, time_cols=("t0", "t1"))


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
    out = load_bars("EUR_USD", "H1", u(2004, 1, 1), None, "development", split=S, root=tmp_path)
    assert out["ts_close"].len() == 2
    with pytest.raises(HoldoutViolation):
        load_bars("EUR_USD", "H1", u(2004, 1, 1), u(2006, 1, 1), "development", split=S, root=tmp_path)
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
