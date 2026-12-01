"""Interactive line plots of chromatograms and spectra with plotly.

plotly is imported inside the functions, so importing hplcdad (and starting
the GUI) does not pay for it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np

INTENSITY_LABEL = "Intensity (mAU)"
AXIS_LABELS = {"time": "Time (min)", "wavelength": "Wavelength (nm)"}


def line_figure(
    xs: Sequence[np.ndarray],
    ys: Sequence[np.ndarray],
    names: Sequence[str],
    *,
    axis: str,
    title: str,
    fig=None,
):
    """Draw one line per (x, y) pair and return the plotly Figure.

    With ``fig`` given, the lines are added to that figure and its title and
    axis labels are left alone; otherwise a new figure is made.
    """
    import plotly.graph_objects as go

    x_label = AXIS_LABELS[axis]
    new = fig is None
    if new:
        fig = go.Figure()

    hover = f"%{{fullData.name}}<br>{x_label}: %{{x:.4g}}<br>{INTENSITY_LABEL}: %{{y:.4g}}<extra></extra>"
    for x, y, name in zip(xs, ys, names):
        fig.add_trace(
            go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(width=1.5), hovertemplate=hover)
        )

    if new:
        fig.update_layout(
            title=title,
            xaxis_title=x_label,
            yaxis_title=INTENSITY_LABEL,
            template="simple_white",   # axis lines and ticks, no background
            hovermode="closest",
        )
        # simple_white has no grid; add a light one behind the data.
        grid = dict(showgrid=True, gridcolor="#e5e5e5", gridwidth=1)
        fig.update_xaxes(**grid)
        fig.update_yaxes(**grid)
    # One line needs no legend (the title names it); more lines do.
    fig.update_layout(showlegend=len(fig.data) > 1)
    return fig


def set_names(names: Sequence[str], run_index: Sequence[int]) -> list[str]:
    """Line names for a set: the sample name, prefixed with the run number when names repeat."""
    counts = Counter(names)
    return [
        f"[{i}] {name}" if counts[name] > 1 else name
        for name, i in zip(names, run_index)
    ]
