"""Matplotlib line plots for D4M associative arrays."""

from typing import Callable, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from D4M import _sparse
from D4M.assoc import Assoc


def _tick_positions(length: int, max_ticks: Optional[int]) -> np.ndarray:
    """Return deterministic, evenly spaced key positions including endpoints."""
    if length <= 0:
        return np.empty(0, dtype=int)
    if max_ticks is None or length <= max_ticks:
        return np.arange(length, dtype=int)
    if max_ticks < 1:
        raise ValueError("max_ticks must be a positive integer or None.")
    if max_ticks == 1:
        return np.array([0], dtype=int)
    return np.unique(np.rint(np.linspace(0, length - 1, max_ticks)).astype(int))


def _format_labels(
    keys: np.ndarray,
    positions: np.ndarray,
    key_formatter: Callable,
    max_label_length: Optional[int],
) -> list:
    if max_label_length is not None and max_label_length < 1:
        raise ValueError("max_label_length must be a positive integer or None.")

    labels = []
    for position in positions:
        label = str(key_formatter(keys[position]))
        if max_label_length is not None and len(label) > max_label_length:
            if max_label_length <= 3:
                label = "." * max_label_length
            else:
                label = label[: max_label_length - 3] + "..."
        labels.append(label)
    return labels


def _get_axes(ax: Optional[Axes]) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    elif not isinstance(ax, Axes):
        raise TypeError("ax must be a matplotlib.axes.Axes or None.")
    return ax


def _plot_line(ax: Axes, x, y, style: Optional[str], **plot_kwargs):
    if style is None:
        return ax.plot(x, y, **plot_kwargs)
    return ax.plot(x, y, style, **plot_kwargs)


def plot(
    assoc: Assoc,
    *,
    ax: Optional[Axes] = None,
    max_ticks: Optional[int] = 10,
    max_label_length: Optional[int] = 20,
    key_formatter: Callable = str,
    legend: bool = True,
    legend_kwargs: Optional[dict] = None,
    style: Optional[str] = ".-",
    **plot_kwargs,
) -> Axes:
    """Plot a numeric associative-array vector or matrix.

    Matrix columns are plotted as series over row-key positions. A row vector
    uses column keys on the x-axis. For MATLAB D4M compatibility, a column
    vector plots its values horizontally and uses row keys on the y-axis.

    Sparse gaps are rendered as numeric zeros. The adjacency is therefore
    converted to a dense array, so memory and rendering costs scale with the
    full row-by-column shape rather than with the number of stored entries.

    The populated Matplotlib axes is returned. This function does not show or
    save the figure and does not modify Matplotlib's backend or global style.
    """
    if not isinstance(assoc, Assoc):
        raise TypeError("assoc must be a D4M.assoc.Assoc.")
    if not isinstance(assoc.val, float):
        raise TypeError("plot supports only associative arrays with numeric values.")
    if not callable(key_formatter):
        raise TypeError("key_formatter must be callable.")

    axes = _get_axes(ax)
    row_count, col_count = assoc.size()
    if row_count == 0 or col_count == 0:
        return axes

    values = np.asarray(_sparse.to_array(assoc.get_adj()))

    if row_count == 1:
        positions = np.arange(col_count)
        _plot_line(axes, positions, values[0, :], style, **plot_kwargs)
        ticks = _tick_positions(col_count, max_ticks)
        axes.set_xticks(ticks)
        axes.set_xticklabels(
            _format_labels(
                assoc.get_col(), ticks, key_formatter, max_label_length
            )
        )
    elif col_count == 1:
        positions = np.arange(row_count)
        _plot_line(axes, values[:, 0], positions, style, **plot_kwargs)
        ticks = _tick_positions(row_count, max_ticks)
        axes.set_yticks(ticks)
        axes.set_yticklabels(
            _format_labels(
                assoc.get_row(), ticks, key_formatter, max_label_length
            )
        )
    else:
        positions = np.arange(row_count)
        legend_positions = np.arange(col_count)
        legend_labels = _format_labels(
            assoc.get_col(), legend_positions, key_formatter, max_label_length
        )
        for col_index, label in enumerate(legend_labels):
            series_kwargs = dict(plot_kwargs)
            series_kwargs["label"] = label
            _plot_line(
                axes,
                positions,
                values[:, col_index],
                style,
                **series_kwargs,
            )

        ticks = _tick_positions(row_count, max_ticks)
        axes.set_xticks(ticks)
        axes.set_xticklabels(
            _format_labels(
                assoc.get_row(), ticks, key_formatter, max_label_length
            )
        )
        if legend:
            axes.legend(**({} if legend_kwargs is None else legend_kwargs))

    return axes


__all__ = ["plot"]
