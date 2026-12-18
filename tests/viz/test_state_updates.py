"""state_updates folding: schema matches smc.core.run_detector output (event_id, known_at, changes JSON string)."""
import datetime as dt
import json

import polars as pl
import pytest

from tcn_alpha.viz import build_figure
from tcn_alpha.viz.__main__ import main
from tcn_alpha.viz.events import parse_events

UTC = dt.timezone.utc
TS = pl.Datetime("us", "UTC")
START = dt.datetime(2026, 3, 9, tzinfo=UTC)
END = dt.datetime(2026, 3, 9, 12, tzinfo=UTC)


def ev(bars, known=15):
    c = bars["ts_close"].to_list()
    return pl.DataFrame([dict(event_id="z1", type="fvg", direction=1, tf="M15", known_at=c[known], anchor_at=c[known - 2],
                              price=None, top=1.108, bottom=1.106, attrs="{}", state=json.dumps({"status": "open"}))],
                        schema={"event_id": pl.String, "type": pl.String, "direction": pl.Int8, "tf": pl.String,
                                "known_at": TS, "anchor_at": TS, "price": pl.Float64, "top": pl.Float64,
                                "bottom": pl.Float64, "attrs": pl.String, "state": pl.String})


def upd(rows):
    return pl.DataFrame([{"event_id": e, "known_at": t, "changes": json.dumps(ch, sort_keys=True, default=str)} for e, t, ch in rows],
                        schema={"event_id": pl.String, "known_at": TS, "changes": pl.String})


def span(fig):
    (z,) = [t for t in fig.data if (t.name or "").startswith("fvg")]
    return min(z.x), max(z.x)


def test_no_updates_runs_to_edge(bars):
    c = bars["ts_close"].to_list()
    assert span(build_figure(bars, ev(bars), START, END, "M15", state_updates=upd([]))) == (c[15], END)
    assert span(build_figure(bars, ev(bars), START, END, "M15")) == (c[15], END)


def test_mitigated_update_ends_box(bars):
    c = bars["ts_close"].to_list()
    u = upd([("z1", c[25], {"mitigated_at": c[25]})])
    fig = build_figure(bars, ev(bars), START, END, "M15", state_updates=u)
    assert span(fig) == (c[15], c[25])
    assert "mitigated_at" in [t for t in fig.data if (t.name or "").startswith("fvg")][0].text


def test_updates_fold_in_order(bars):
    c = bars["ts_close"].to_list()
    # frame order is reversed on purpose: known_at order must win. Earliest key (mitigated) is c[30]; later filled_at c[26] (== its update known_at) is earliest overall.
    u = upd([("z1", c[26], {"filled_at": c[26], "status": "filled"}), ("z1", c[20], {"mitigated_at": c[30], "status": "partial"})])
    (it,) = parse_events(ev(bars), state_updates=u, as_of=END)
    assert it.state["status"] == "filled" and it.ended_at == c[26]
    u2 = upd([("z1", c[28], {"ended_at": c[28]}), ("z1", c[20], {"mitigated_at": c[24]})])
    (it,) = parse_events(ev(bars), state_updates=u2, as_of=END)
    assert it.ended_at == c[28]  # ended_at takes precedence over the *_at keys


def test_update_after_chart_end_ignored(bars):
    c = bars["ts_close"].to_list()
    end = c[30]
    u = upd([("z1", c[25], {"mitigated_at": c[25]}), ("z1", c[40], {"mitigated_at": c[40], "status": "late"})])
    (it,) = parse_events(ev(bars), state_updates=u, as_of=end)
    assert it.ended_at == c[25] and it.state["status"] == "open"
    fig = build_figure(bars, ev(bars), START, end, "M15", state_updates=upd([("z1", c[40], {"mitigated_at": c[40]})]))
    assert span(fig) == (c[15], end)


def test_update_before_event_known_at_raises(bars):
    c = bars["ts_close"].to_list()
    with pytest.raises(ValueError, match="look-ahead"):
        build_figure(bars, ev(bars), START, END, "M15", state_updates=upd([("z1", c[10], {"mitigated_at": c[12]})]))


def test_cli_state_updates(tmp_path):
    from .conftest import make_bars  # development-era dates: the CLI guards --bars files

    bars = make_bars(t0=dt.datetime(2015, 3, 9, tzinfo=UTC))
    c = bars["ts_close"].to_list()
    bars.write_parquet(tmp_path / "b.parquet")
    ev(bars).write_parquet(tmp_path / "e.parquet")
    upd([("z1", c[25], {"mitigated_at": c[25]})]).write_parquet(tmp_path / "u.parquet")
    out = tmp_path / "o.html"
    assert main(["--tf", "M15", "--start", "2015-03-09", "--end", "2015-03-09T12:00", "--bars", str(tmp_path / "b.parquet"),
                 "--events", str(tmp_path / "e.parquet"), "--state-updates", str(tmp_path / "u.parquet"), "--out", str(out)]) == 0
    assert out.exists()
