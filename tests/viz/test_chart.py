import datetime as dt

import polars as pl
import pytest

from tcn_alpha.viz import EXAMPLE_D11, build_figure, render

UTC = dt.timezone.utc
START = dt.datetime(2026, 3, 9, tzinfo=UTC)
END = dt.datetime(2026, 3, 9, 12, tzinfo=UTC)


def by_name(fig, prefix):
    return [t for t in fig.data if (t.name or "").startswith(prefix)]


def test_render_writes_html(bars, events, tmp_path):
    out = render(bars, events, START, END, "M15", tmp_path / "c.html", sessions=EXAMPLE_D11,
                 show_spread=True, show_band=True)
    assert out.exists() and out.stat().st_size > 1000
    assert "plotly" in out.read_text()[:5000].lower() or out.stat().st_size > 5000


def test_events_drawn_at_known_at_not_anchor(bars, events):
    fig = build_figure(bars, events, START, END, "M15")
    c = bars["ts_close"].to_list()
    (pt,) = by_name(fig, "swing_high")
    assert list(pt.x) == [c[10]]  # known_at, not anchor c[7]
    assert pt.y[0] == 1.1050
    # faint connector reaches back to the anchor but ends at known_at
    conns = [t for t in fig.data if t.hoverinfo == "skip" and t.x is not None and len(t.x) == 2]
    assert any(c[7] in t.x and t.x[1] == c[10] for t in conns)


def test_level_and_zone_extents(bars, events):
    fig = build_figure(bars, events, START, END, "M15", show_anchor=False)
    c = bars["ts_close"].to_list()
    (lv,) = by_name(fig, "pdh")
    assert list(lv.x) == [c[5], c[30]]  # known_at -> swept_at
    zones = by_name(fig, "fvg")
    spans = sorted((min(z.x), max(z.x)) for z in zones)
    assert spans == [(c[15], END), (c[20], c[35])]  # open zone runs to chart end


def test_no_connector_when_disabled(bars, events):
    fig = build_figure(bars, events, START, END, "M15", show_anchor=False)
    assert not [t for t in fig.data if t.hoverinfo == "skip"]


def test_empty_range(bars, events, tmp_path):
    far = dt.datetime(2030, 1, 1, tzinfo=UTC)
    out = render(bars, events, far, far + dt.timedelta(days=1), "M15", tmp_path / "e.html")
    assert out.exists()
    assert "No bars in range" in out.read_text()


def test_events_none_and_empty(bars, tmp_path):
    render(bars, None, START, END, "M15", tmp_path / "a.html")
    render(bars, pl.DataFrame(), START, END, "M15", tmp_path / "b.html")


def test_off_grid_known_at_warns(bars, events):
    bad = events.with_columns(known_at=pl.col("known_at") + pl.duration(minutes=1))
    with pytest.warns(UserWarning, match="not on a bar close"):
        build_figure(bars, bad, START, END, "M15")


def test_other_tf_events_filtered(bars, events):
    ev = events.with_columns(tf=pl.lit("H1"))
    fig = build_figure(bars, ev, START, END, "M15")
    assert not by_name(fig, "swing_high")
    assert by_name(build_figure(bars, ev, START, END, "M15", include_other_tfs=True), "swing_high")


def test_weekend_gap_hidden(bars):
    gap = pl.concat([bars.head(20), bars.tail(20).with_columns(pl.col("ts_close") + pl.duration(days=2))])
    fig = build_figure(gap, None, START, START + dt.timedelta(days=4), "M15")
    assert len(fig.layout.xaxis.rangebreaks) == 1
    assert len(build_figure(bars, None, START, END, "M15").layout.xaxis.rangebreaks) == 0
