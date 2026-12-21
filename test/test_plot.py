import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

import D4M._sparse as _sparse
from D4M.assoc import Assoc
from D4M.plot import d4m_matplotlib, plot, spy


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def numeric_assoc(row, col, values):
    adj = _sparse.from_dense(np.asarray(values, dtype=float))
    return Assoc(row, col, 1.0, adj, aggregate="unique")


def tick_text(axis):
    return [label.get_text() for label in axis.get_ticklabels()]


def test_public_namespace_exposes_matplotlib_backend():
    assert plot is d4m_matplotlib.plot


def test_matrix_plots_columns_with_row_ticks_legend_and_sparse_zeros():
    assoc = numeric_assoc(
        ["r0", "r1", "r2"],
        ["first", "second"],
        [[1, 0], [0, 4], [3, 0]],
    )

    axes = plot(assoc)

    assert len(axes.lines) == 2
    np.testing.assert_array_equal(axes.lines[0].get_xdata(), [0, 1, 2])
    np.testing.assert_array_equal(axes.lines[0].get_ydata(), [1, 0, 3])
    np.testing.assert_array_equal(axes.lines[1].get_ydata(), [0, 4, 0])
    assert tick_text(axes.xaxis) == ["r0", "r1", "r2"]
    assert [text.get_text() for text in axes.get_legend().get_texts()] == [
        "first",
        "second",
    ]


def test_row_vector_uses_column_keys_without_automatic_legend():
    assoc = numeric_assoc(["row"], ["a", "b", "c"], [[2, 0, 6]])

    axes = plot(assoc)

    np.testing.assert_array_equal(axes.lines[0].get_xdata(), [0, 1, 2])
    np.testing.assert_array_equal(axes.lines[0].get_ydata(), [2, 0, 6])
    assert tick_text(axes.xaxis) == ["a", "b", "c"]
    assert axes.get_legend() is None


def test_column_vector_uses_values_on_x_and_row_keys_on_y():
    assoc = numeric_assoc(["a", "b", "c"], ["column"], [[2], [0], [6]])

    axes = plot(assoc)

    np.testing.assert_array_equal(axes.lines[0].get_xdata(), [2, 0, 6])
    np.testing.assert_array_equal(axes.lines[0].get_ydata(), [0, 1, 2])
    assert tick_text(axes.yaxis) == ["a", "b", "c"]
    assert axes.get_legend() is None


def test_plot_samples_ticks_formats_labels_reuses_axes_and_forwards_kwargs():
    keys = ["key-{}-long".format(index) for index in range(20)]
    assoc = numeric_assoc(keys, ["value"], np.arange(20).reshape(20, 1) + 1)
    _, supplied_axes = plt.subplots()

    axes = plot(
        assoc,
        ax=supplied_axes,
        max_ticks=4,
        max_label_length=8,
        key_formatter=lambda key: str(key).upper(),
        style=None,
        color="red",
        marker="x",
    )

    assert axes is supplied_axes
    ticks = axes.get_yticks().astype(int)
    assert len(ticks) <= 4
    assert ticks[0] == 0
    assert ticks[-1] == 19
    assert tick_text(axes.yaxis)[0] == "KEY-0..."
    assert axes.lines[0].get_color() == "red"
    assert axes.lines[0].get_marker() == "x"


def test_plot_handles_empty_and_single_point_arrays():
    empty_axes = plot(Assoc([], [], []))
    point_axes = plot(numeric_assoc(["r"], ["c"], [[5]]))

    assert empty_axes.lines == []
    assert len(point_axes.lines) == 1
    assert point_axes.get_xlim()[0] != point_axes.get_xlim()[1]
    assert point_axes.get_ylim()[0] != point_axes.get_ylim()[1]


def test_plot_rejects_nonnumeric_assoc_and_invalid_tick_options():
    with pytest.raises(TypeError, match="numeric"):
        plot(Assoc(["r"], ["c"], ["value"]))

    assoc = numeric_assoc(["r0", "r1"], ["c"], [[1], [2]])
    with pytest.raises(ValueError, match="max_ticks"):
        plot(assoc, max_ticks=0)
    with pytest.raises(ValueError, match="max_label_length"):
        plot(assoc, max_label_length=0)


def test_plot_does_not_call_show(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: pytest.fail("show must not be called"))
    plot(numeric_assoc(["r"], ["c"], [[1]]))


def test_spy_plots_stored_coordinates_with_assoc_axis_labels():
    assoc = numeric_assoc(
        ["row0", "row1", "row2"],
        ["col0", "col1", "col2", "col3"],
        [[0, 2, 0, 0], [0, 0, 0, 4], [5, 0, 0, 0]],
    )
    _, supplied_axes = plt.subplots()

    axes = spy(assoc, ax=supplied_axes, color="purple")

    assert axes is supplied_axes
    assert len(axes.lines) == 1
    np.testing.assert_array_equal(axes.lines[0].get_xdata(), [1, 3, 0])
    np.testing.assert_array_equal(axes.lines[0].get_ydata(), [0, 1, 2])
    assert axes.lines[0].get_color() == "purple"
    assert tick_text(axes.xaxis) == ["col0", "col1", "col2", "col3"]
    assert tick_text(axes.yaxis) == ["row0", "row1", "row2"]
    assert axes.get_ylim()[0] > axes.get_ylim()[1]


def test_spy_accepts_nonnumeric_and_empty_assoc_without_showing(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: pytest.fail("show must not be called"))

    text_axes = spy(Assoc(["r"], ["c"], ["value"]))
    empty_axes = spy(Assoc([], [], []))

    assert len(text_axes.lines) == 1
    assert len(empty_axes.lines) == 1
