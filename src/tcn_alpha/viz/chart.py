"""Interactive HTML chart: mid candles + detector events, drawn at when they were KNOWN.

Time axis: each candle sits at its `ts_close` (UTC), the same key as `known_at`. An event confirmed on
the bar that closed at t therefore appears vertically on that bar's candle, never at its anchor.
The anchor is shown only as a faint dotted connector (confirmation lag) with a hollow marker.
"""

from __future__ import annotations

import datetime as dt
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from tcn_alpha.viz.events import LEVEL_TYPES, Item, end_key, parse_events, to_utc
from tcn_alpha.viz.sessions import Window, intervals

COLORS = {1: "#1f77b4", -1: "#e8590c", 0: "#6b7280"}  # blue = bullish (+1), orange = bearish (-1)
FILL = {1: "rgba(31,119,180,0.18)", -1: "rgba(232,89,12,0.18)", 0: "rgba(107,114,128,0.18)"}
SYMBOL = {1: "triangle-up", -1: "triangle-down", 0: "diamond"}
WEEKEND_MIN_GAP = dt.timedelta(hours=4)


def _hover(it: Item) -> str:
    lag = it.known_at - it.anchor_at
    rows = [f"<b>{it.type}</b> {it.event_id} dir={it.direction:+d}" + (f" tf={it.tf}" if it.tf else ""),
            f"known_at {it.known_at:%Y-%m-%d %H:%M} UTC",
            f"anchor_at {it.anchor_at:%Y-%m-%d %H:%M} UTC (lag {lag})"]
    if it.kind == "zone":
        rows.append(f"zone {it.bottom:.5f} - {it.top:.5f}")
    else:
        rows.append(f"price {it.price:.5f}")
    if it.born_ended:
        what = "invalidated" if end_key(it.state) == "invalidated_at" else "ended"
        rows.append(f"<b>born {what}</b>: already {what} at {it.ended_at:%Y-%m-%d %H:%M} UTC "
                    f"when it became knowable (replayed to known_at)")
    elif it.ended_at:
        rows.append(f"ended_at {it.ended_at:%Y-%m-%d %H:%M} UTC")
    rows += [f"{k}: {v}" for k, v in {**it.attrs, **{f"state.{k}": v for k, v in it.state.items()}}.items()]
    return "<br>".join(rows)


def _rangebreaks(ts: list[dt.datetime]) -> list[dict]:
    """Hide market-closed gaps (weekends) between consecutive bars; never fills or invents bars."""
    if len(ts) < 3:
        return []
    deltas = sorted(b - a for a, b in zip(ts, ts[1:]))
    step = deltas[len(deltas) // 2]
    out = []
    for a, b in zip(ts, ts[1:]):
        if b - a > max(WEEKEND_MIN_GAP, 3 * step):
            lo, hi = a + step / 2, b - step / 2
            out.append({"values": [lo.isoformat()], "dvalue": int((hi - lo).total_seconds() * 1000)})
    return out


def build_figure(bars: pl.DataFrame, events: pl.DataFrame | None, start: Any, end: Any, tf: str, *,
                 sessions: Sequence[Window] = (), show_anchor: bool = True, show_spread: bool = False,
                 show_band: bool = False, include_other_tfs: bool = False,
                 state_updates: pl.DataFrame | None = None,
                 level_types: frozenset[str] = LEVEL_TYPES, title: str | None = None) -> go.Figure:
    t0, t1 = to_utc(start), to_utc(end)
    if t1 < t0:
        raise ValueError("end precedes start")
    b = bars.filter((pl.col("ts_close") >= t0) & (pl.col("ts_close") <= t1)).sort("ts_close")
    rows = 2 if show_spread else 1
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.8, 0.2] if show_spread else [1.0])
    fig.update_layout(title=title or f"{tf} {t0:%Y-%m-%d %H:%M} to {t1:%Y-%m-%d %H:%M} UTC (candles at ts_close)",
                      xaxis_rangeslider_visible=False, template="plotly_white", hovermode="closest",
                      legend={"groupclick": "toggleitem"})
    fig.update_xaxes(range=[t0, t1])
    if b.height == 0:
        fig.add_annotation(text=f"No bars in range for {tf}", showarrow=False, xref="paper", yref="paper",
                           x=0.5, y=0.5, font={"size": 18})
        return fig

    ts = b["ts_close"].to_list()
    fig.add_trace(go.Candlestick(
        x=ts, open=b["mid_o"], high=b["mid_h"], low=b["mid_l"], close=b["mid_c"], name="mid",
        increasing={"line": {"color": "#9ca3af"}, "fillcolor": "#e5e7eb"},
        decreasing={"line": {"color": "#374151"}, "fillcolor": "#4b5563"}, whiskerwidth=0.4), row=1, col=1)
    if show_band:
        for col, nm in (("bid_c", "bid close"), ("ask_c", "ask close")):
            fig.add_trace(go.Scatter(x=ts, y=b[col], mode="lines", name=nm, line={"width": 1, "color": "#a78bfa"},
                                     fill="tonexty" if col == "ask_c" else None,
                                     fillcolor="rgba(167,139,250,0.15)"), row=1, col=1)
    if show_spread:
        fig.add_trace(go.Scatter(x=ts, y=b["spread_mean"] * 1e4, mode="lines", name="spread mean (pips)",
                                 line={"width": 1, "color": "#6b7280"}), row=2, col=1)
        fig.update_yaxes(title_text="spread (pips)", row=2, col=1)

    for w in sessions:
        for s, e in intervals(w, t0, t1):
            fig.add_vrect(x0=s, x1=e, fillcolor=w.color, line_width=0, layer="below", row="all", col=1)
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=w.name,
                                 marker={"size": 10, "symbol": "square", "color": w.color.replace("0.1", "0.5")}))

    if events is not None and events.height:
        _draw_events(fig, parse_events(events, level_types, state_updates=state_updates, as_of=t1), tf, t0, t1, ts, show_anchor, include_other_tfs)

    fig.update_xaxes(rangebreaks=_rangebreaks(ts))
    return fig


def _draw_events(fig: go.Figure, items: list[Item], tf: str, t0: dt.datetime, t1: dt.datetime,
                 bar_ts: list[dt.datetime], show_anchor: bool, other_tfs: bool) -> None:
    known_set = set(bar_ts)
    seen: set[str] = set()
    off_grid = 0
    for it in items:
        if not other_tfs and it.tf is not None and it.tf != tf:
            continue
        end = it.ended_at or t1
        if it.known_at > t1 or end < t0 or (it.kind == "point" and it.known_at < t0):
            continue
        if it.known_at not in known_set and it.known_at >= t0:
            off_grid += 1
        name = f"{it.type} {'+' if it.direction > 0 else '-' if it.direction < 0 else '0'}"
        legend = {"legendgroup": name, "name": name, "showlegend": name not in seen}
        seen.add(name)
        col, hover = COLORS[it.direction], _hover(it)
        x0 = max(it.known_at, t0)  # a level/zone known before the window is clipped at the left edge only
        ref = it.price if it.kind != "zone" else (it.top + it.bottom) / 2
        if it.born_ended:  # dead on arrival: drawn anchor_at -> end, dashed + grey (never extends past end)
            x0b = max(it.anchor_at, t0)
            fig.add_trace(go.Scatter(x=[x0b, end, end, x0b, x0b], y=[it.bottom, it.bottom, it.top, it.top, it.bottom],
                                     mode="lines", fill="toself", fillcolor="rgba(156,163,175,0.12)", hoveron="fills",
                                     text=hover, hoverinfo="text", line={"width": 1, "color": "#9ca3af", "dash": "dash"},
                                     **legend), row=1, col=1)
            continue
        if show_anchor and it.anchor_at < it.known_at:
            fig.add_trace(go.Scatter(x=[it.anchor_at, it.known_at], y=[ref, ref], mode="lines+markers",
                                     line={"width": 1, "dash": "dot", "color": col}, opacity=0.35,
                                     marker={"size": [6, 0], "symbol": "circle-open", "color": col},
                                     hoverinfo="skip", showlegend=False, legendgroup=name), row=1, col=1)
        if it.kind == "point":
            fig.add_trace(go.Scatter(x=[it.known_at], y=[it.price], mode="markers", hovertext=[hover],
                                     hoverinfo="text", marker={"symbol": SYMBOL[it.direction], "size": 10,
                                     "color": col, "line": {"width": 1, "color": "white"}}, **legend), row=1, col=1)
        elif it.kind == "level":
            fig.add_trace(go.Scatter(x=[x0, end], y=[it.price, it.price], mode="lines+markers", hovertext=[hover] * 2,
                                     hoverinfo="text", line={"width": 1.5, "color": col},
                                     marker={"size": [8 if it.known_at >= t0 else 0, 9 if it.ended_at else 0],
                                             "symbol": ["circle", "x"], "color": col}, **legend), row=1, col=1)
        else:
            fig.add_trace(go.Scatter(x=[x0, end, end, x0, x0], y=[it.bottom, it.bottom, it.top, it.top, it.bottom],
                                     mode="lines", fill="toself", fillcolor=FILL[it.direction], hoveron="fills",
                                     text=hover, hoverinfo="text", line={"width": 1, "color": col}, **legend),
                          row=1, col=1)
    if off_grid:
        warnings.warn(f"{off_grid} event(s) have known_at not on a bar close in range; check detector timing",
                      stacklevel=3)


def render(bars: pl.DataFrame, events: pl.DataFrame | None, start: Any, end: Any, tf: str,
           out_path: str | Path, **kwargs: Any) -> Path:
    """Write the chart to `out_path` (.html, or .png/.svg/.pdf if kaleido is installed). See build_figure."""
    out = Path(out_path)
    fig = build_figure(bars, events, start, end, tf, **kwargs)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".html":
        fig.write_html(out, include_plotlyjs="cdn")
    else:
        fig.write_image(out)  # needs kaleido
    return out
