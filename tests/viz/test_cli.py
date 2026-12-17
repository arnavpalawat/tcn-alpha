import datetime as dt

import polars as pl
import pytest

from tcn_alpha.data import bars as bars_mod
from tcn_alpha.data import splits
from tcn_alpha.viz.__main__ import main, parse_window

from .conftest import make_bars, make_events

UTC = dt.timezone.utc


def test_cli_renders_from_files(tmp_path):
    bars = make_bars(t0=dt.datetime(2015, 3, 9, tzinfo=UTC))  # development dates; the guard checks --bars files too
    events = make_events(bars)
    bars.write_parquet(tmp_path / "bars.parquet")
    events.drop("attrs", "state").write_parquet(tmp_path / "ev.parquet")  # attrs/state are optional
    out = tmp_path / "o.html"
    rc = main(["--tf", "M15", "--start", "2015-03-09", "--end", "2015-03-09T12:00", "--bars", str(tmp_path / "bars.parquet"),
               "--events", str(tmp_path / "ev.parquet"), "--sessions", "London KZ=02:00-05:00", "--out", str(out)])
    assert rc == 0 and out.exists()


def test_bad_session():
    with pytest.raises(SystemExit):
        parse_window("nonsense", "America/New_York")


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("TCN_ALPHA_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("TCN_ALPHA_ROOT", str(tmp_path / "root"))
    return tmp_path / "data"


def _write_year(root, year, t0):
    p = bars_mod.bars_path(root, "EUR_USD", "M15", year)
    p.parent.mkdir(parents=True, exist_ok=True)
    make_bars(t0=t0).write_parquet(p)


def _args(out, start, end, *extra):
    return ["--tf", "M15", "--start", start, "--end", end, "--out", str(out), *extra]


def test_cli_data_dir_reads_through_guard(data_root, tmp_path):
    _write_year(data_root, 2015, dt.datetime(2015, 3, 9, tzinfo=UTC))
    out = tmp_path / "o.html"
    assert main(_args(out, "2015-03-09", "2015-03-09T12:00")) == 0 and out.exists()


def test_cli_refuses_sealed_window_and_never_opens_sealed_file(data_root, tmp_path, monkeypatch):
    _write_year(data_root, 2024, dt.datetime(2024, 3, 11, tzinfo=UTC))
    opened = []
    real = splits._read_year
    monkeypatch.setattr(splits, "_read_year", lambda p: opened.append(p.name) or real(p))
    for purpose in ("development", "validation"):
        with pytest.raises(SystemExit, match="refused"):
            main(_args(tmp_path / "o.html", "2024-03-11", "2024-03-11T12:00", "--purpose", purpose))
    assert opened == [] and not (tmp_path / "o.html").exists()


def test_cli_purpose_ranges_and_holdout_flag_rejected(data_root, tmp_path):
    _write_year(data_root, 2022, dt.datetime(2022, 3, 7, tzinfo=UTC))
    a = ("2022-03-07", "2022-03-07T12:00")
    with pytest.raises(SystemExit, match="refused"):  # validation dates under the default (development) purpose
        main(_args(tmp_path / "o.html", *a))
    assert main(_args(tmp_path / "o.html", *a, "--purpose", "validation")) == 0
    with pytest.raises(SystemExit):  # holdout is not an accepted choice
        main(_args(tmp_path / "o.html", *a, "--purpose", "holdout"))


def test_cli_bars_file_is_guarded_too(tmp_path):
    make_bars().write_parquet(tmp_path / "b.parquet")  # 2026 bars
    with pytest.raises(SystemExit, match="refused"):
        main(_args(tmp_path / "o.html", "2026-03-09", "2026-03-09T12:00", "--bars", str(tmp_path / "b.parquet")))
