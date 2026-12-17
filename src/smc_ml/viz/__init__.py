"""Chart viewer for detector sign-off (P1.1): render(bars, events, start, end, tf, out_path, ...)."""

from smc_ml.viz.chart import build_figure, render
from smc_ml.viz.sessions import EXAMPLE_D11, Window

__all__ = ["render", "build_figure", "Window", "EXAMPLE_D11"]
