"""Chart viewer for detector sign-off (P1.1): render(bars, events, start, end, tf, out_path, ...)."""

from tcn_alpha.viz.chart import build_figure, render
from tcn_alpha.viz.sessions import EXAMPLE_D11, Window

__all__ = ["render", "build_figure", "Window", "EXAMPLE_D11"]
