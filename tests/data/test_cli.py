import pytest

from smc_ml.data import cli


def test_rejects_inverted_range():
    with pytest.raises(SystemExit):
        cli.main(["build", "--start", "2010-02-01", "--end", "2010-01-01"])


def test_months_span():
    import datetime as dt

    assert list(cli._months(dt.date(2010, 11, 15), dt.date(2011, 2, 1))) == [(2010, 11), (2010, 12), (2011, 1)]
