import pytest

from tcn_alpha.viz.__main__ import main, parse_window


def test_cli_renders_from_files(bars, events, tmp_path):
    bars.write_parquet(tmp_path / "bars.parquet")
    events.drop("attrs", "state").write_parquet(tmp_path / "ev.parquet")  # attrs/state are optional
    out = tmp_path / "o.html"
    rc = main(["--tf", "M15", "--start", "2026-03-09", "--end", "2026-03-09T12:00", "--bars", str(tmp_path / "bars.parquet"),
               "--events", str(tmp_path / "ev.parquet"), "--sessions", "London KZ=02:00-05:00", "--out", str(out)])
    assert rc == 0 and out.exists()


def test_bad_session():
    with pytest.raises(SystemExit):
        parse_window("nonsense", "America/New_York")
