"""Sparse structure plots for D4M associative arrays."""

from typing import Callable, Optional

import numpy as np
from matplotlib.axes import Axes

from D4M import _sparse
from D4M.assoc import Assoc
from .d4m_matplotlib import _format_labels, _get_axes, _tick_positions


def _marker_size(dimension: int) -> float:
    if dimension <= 1:
        return 3.0
    return float(np.clip(3.0 - (dimension - 1) * 2.9 / 999, 0.1, 3.0))


def spy(
    assoc: Assoc,
    *,
    ax: Optional[Axes] = None,
    max_ticks: Optional[int] = 10,
    max_label_length: Optional[int] = 20,
    key_formatter: Callable = str,
    **plot_kwargs,
) -> Axes:
    """Plot the stored structure of an associative array without densifying it.

    Column keys label the x-axis and row keys label the y-axis. The y-axis is
    inverted so the first associative-array row appears at the top. Keyword
    arguments are passed to Matplotlib's ``Axes.plot``.
    """
    if not isinstance(assoc, Assoc):
        raise TypeError("assoc must be a D4M.assoc.Assoc.")
    if not callable(key_formatter):
        raise TypeError("key_formatter must be callable.")

    axes = _get_axes(ax)
    row_count, col_count = assoc.size()
    row, col, _ = _sparse.get_coo_params(assoc.get_adj())

    defaults = {
        "linestyle": "None",
        "marker": "s",
        "markersize": _marker_size(max(row_count, col_count)),
    }
    defaults.update(plot_kwargs)
    axes.plot(col, row, **defaults)

    col_ticks = _tick_positions(col_count, max_ticks)
    row_ticks = _tick_positions(row_count, max_ticks)
    axes.set_xticks(col_ticks)
    axes.set_xticklabels(
        _format_labels(
            assoc.get_col(), col_ticks, key_formatter, max_label_length
        )
    )
    axes.set_yticks(row_ticks)
    axes.set_yticklabels(
        _format_labels(
            assoc.get_row(), row_ticks, key_formatter, max_label_length
        )
    )

    if col_count:
        axes.set_xlim(-0.5, col_count - 0.5)
    if row_count:
        axes.set_ylim(row_count - 0.5, -0.5)
    axes.set_aspect("auto")
    return axes


__all__ = ["spy"]
