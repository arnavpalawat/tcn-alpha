import pytest

from tcn_alpha.data import cli


def test_rejects_inverted_range():
    with pytest.raises(SystemExit):
        cli.main(["build", "--start", "2010-02-01", "--end", "2010-01-01"])


def test_months_span():
    import datetime as dt

    assert list(cli._months(dt.date(2010, 11, 15), dt.date(2011, 2, 1))) == [(2010, 11), (2010, 12), (2011, 1)]


def test_years_end_exclusive():
    import datetime as dt
    import types

    a = types.SimpleNamespace(start=dt.date(2010, 1, 1), end=dt.date(2012, 1, 1))
    assert cli._years(a) == [2010, 2011]


def test_sealed_cutoff_caps_crosscheck_dates():
    import datetime as dt

    assert cli._sealed_cutoff(dt.date(2026, 12, 17)) == dt.date(2024, 1, 1)
    assert cli._sealed_cutoff(dt.date(2015, 6, 1)) == dt.date(2015, 6, 1)
