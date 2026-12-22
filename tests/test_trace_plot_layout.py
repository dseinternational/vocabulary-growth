# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The trace plot is sized for its panel grid, not squeezed into a fixed figure.

A fixed A5 figure held up to 40 panels in ten short rows, so titles overlapped
tick labels and constrained layout collapsed (notes/202610101215).
"""

import warnings

import arviz as az
import dse_research_utils.plot.styles as plot_styles
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

from vocab_growth.models.diagnostics_utils import (
    TRACE_PLOT_COLUMNS,
    TRACE_PLOT_COORDINATE_TITLE_HEIGHT,
    TRACE_PLOT_PANEL_SIZE,
    plot_trace,
    trace_plot_figsize,
)

PANEL_WIDTH, PANEL_HEIGHT = TRACE_PLOT_PANEL_SIZE


# Under the project style, the old fixed figure left 40 panels 0.38 inches tall
# and this layout leaves them 0.71.
MIN_PANEL_HEIGHT_INCHES = 0.6


@pytest.fixture(autouse=True)
def report_style():
    """Draw with the fit reports' fonts, whose size the layout must allow for."""
    with plt.style.context(plot_styles.DEFAULT_STYLE_DICT):
        yield
    plt.close("all")


def test_figsize_grows_with_rows_at_a_fixed_panel_size():
    assert trace_plot_figsize(40) == pytest.approx(
        (TRACE_PLOT_COLUMNS * PANEL_WIDTH, 10.5 * PANEL_HEIGHT)
    )
    assert trace_plot_figsize(5) == pytest.approx(
        (TRACE_PLOT_COLUMNS * PANEL_WIDTH, 2.5 * PANEL_HEIGHT)
    )


def test_a_short_plot_does_not_stretch_its_panels():
    assert trace_plot_figsize(3) == pytest.approx((3 * PANEL_WIDTH, 1.5 * PANEL_HEIGHT))


def test_coordinate_titles_add_height_per_row():
    plain = trace_plot_figsize(8)
    titled = trace_plot_figsize(8, coordinate_titles=True)

    assert titled[0] == plain[0]
    assert titled[1] - plain[1] == pytest.approx(
        2.5 * TRACE_PLOT_COORDINATE_TITLE_HEIGHT
    )


def test_figsize_rejects_an_empty_plot():
    with pytest.raises(ValueError, match="at least one panel"):
        trace_plot_figsize(0)


def test_forty_panels_lay_out_without_collapsing():
    names = [f"kappa_excess_young_{i}" for i in range(40)]
    trace = _trace({name: () for name in names})

    figure = _plot_without_layout_warnings(trace, names)

    assert tuple(figure.get_size_inches()) == pytest.approx(trace_plot_figsize(40))
    _assert_panels_have_room(figure, 40)


def test_vector_parameters_get_room_for_coordinate_titles():
    trace = _trace({"tau": (4,), "intercept": ()})

    figure = _plot_without_layout_warnings(trace, ["tau", "intercept"])

    assert tuple(figure.get_size_inches()) == pytest.approx(
        trace_plot_figsize(5, coordinate_titles=True)
    )
    _assert_panels_have_room(figure, 5)


def _plot_without_layout_warnings(trace, var_names):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        figure = plot_trace(trace, var_names)
        figure.canvas.draw()

    layout_warnings = [w for w in caught if "constrained_layout" in str(w.message)]
    assert not layout_warnings, [str(w.message) for w in layout_warnings]
    return figure


def _assert_panels_have_room(figure, n_panels):
    # A wrapped grid keeps empty axes after the last panel; they have no title.
    panels = [ax for ax in figure.axes if ax.get_title()]
    assert len(panels) == n_panels
    renderer = figure.canvas.get_renderer()
    for ax in panels:
        height = ax.get_window_extent(renderer).height / figure.dpi
        assert height > MIN_PANEL_HEIGHT_INCHES, (ax.get_title(), height)


def _trace(shapes):
    rng = np.random.default_rng(0)
    data_vars = {}
    # Sampled traces carry these coordinates, and ArviZ needs ``chain`` to draw
    # one line per chain. ``from_dict`` stopped adding them to xarray inputs in 1.4.
    coords = {"chain": np.arange(2), "draw": np.arange(20)}
    for name, shape in shapes.items():
        dims = ("chain", "draw") + tuple(f"{name}_dim_{i}" for i in range(len(shape)))
        data_vars[name] = (dims, rng.normal(size=(2, 20, *shape)))
    return az.from_dict({"posterior": xr.Dataset(data_vars, coords=coords)})
