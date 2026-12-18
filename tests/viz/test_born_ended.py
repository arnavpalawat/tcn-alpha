"""Zones born already ended (initial state replayed past known_at): drawn dashed/grey, labelled, not an error."""
import datetime as dt
import json

import polars as pl
import pytest

from tcn_alpha.smc import suite
from tcn_alpha.viz import build_figure
from tcn_alpha.viz.events import parse_events

from .test_state_updates import END, START, TS, ev, upd

UTC = dt.timezone.utc


def born(bars, key="invalidated_at", end_idx=14, known=15):
    c = bars["ts_close"].to_list()
    e = ev(bars, known=known).with_columns(pl.lit(json.dumps({key: c[end_idx].isoformat()})).alias("state"))
    return e, c


def test_born_invalidated_zone_parses_and_renders(bars):
    e, c = born(bars)
    (it,) = parse_events(e)
    assert it.born_ended and it.ended_at == c[14] and it.known_at == c[15]
    fig = build_figure(bars, e, START, END, "M15")
    (z,) = [t for t in fig.data if (t.name or "").startswith("fvg")]
    assert (min(z.x), max(z.x)) == (c[13], c[14])  # anchor_at -> end, never extends past the end
    assert z.line.dash == "dash"
    assert "born invalidated" in z.text and "when it became knowable" in z.text


def test_born_ended_wording_and_end_equal_known_at(bars):
    e, c = born(bars, key="mitigated_at", end_idx=15)  # end == known_at is not born ended
    (it,) = parse_events(e)
    assert not it.born_ended
    e, c = born(bars, key="mitigated_at", end_idx=14)
    assert "born ended" in build_figure(bars, e, START, END, "M15").data[-1].text


def test_end_before_anchor_still_raises(bars):
    e, _ = born(bars, end_idx=10)  # anchor is c[13]
    with pytest.raises(ValueError, match="anchor_at"):
        parse_events(e)


def test_born_ended_level_still_raises(bars):
    c = bars["ts_close"].to_list()
    lv = pl.DataFrame([dict(event_id="l1", type="pdh", direction=1, tf="M15", known_at=c[15], anchor_at=c[12], price=1.1,
                            top=None, bottom=None, attrs="{}", state=json.dumps({"swept_at": c[14].isoformat()}))])
    with pytest.raises(ValueError, match="precedes known_at"):
        parse_events(lv)


def test_update_reporting_end_before_its_own_known_at_raises(bars):
    c = bars["ts_close"].to_list()
    with pytest.raises(ValueError, match="before itself"):
        parse_events(ev(bars), state_updates=upd([("z1", c[20], {"mitigated_at": c[18]})]))


def test_born_ended_does_not_hide_normal_zones(bars):
    e, c = born(bars)
    assert build_figure(bars, pl.concat([e, ev(bars).with_columns(pl.lit("z2").alias("event_id"))]), START, END, "M15")


def test_suite_chart_path_records_no_chart_error(bars, tmp_path):
    e, c = born(bars)
    e = e.with_columns(pl.lit("order_block").alias("detector"), pl.lit("ob").alias("type"))
    res = suite.SuiteResult(e, upd([]).with_columns(pl.lit("order_block").alias("detector")), pl.DataFrame(), {})
    (tmp_path / "c").mkdir()
    errs: list[str] = []
    paths = suite.render_charts(res, bars.rename({"ts_close": suite.TS}) if suite.TS != "ts_close" else bars,
                                "M15", tmp_path / "c", 1, errs)
    assert errs == [] and len(paths) == 1
    assert "born invalidated" in (tmp_path / "c" / paths[0].rsplit("/", 1)[1]).read_text()
