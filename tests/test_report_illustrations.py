# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check the simulated report figures against the definitions they illustrate."""

from __future__ import annotations

import dse_research_utils.plot.styles as plot_styles
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex
from scipy.special import expit

from vocab_growth import report_illustrations as illustrations
from vocab_growth.models.definitions import MODEL_REGISTRY


@pytest.fixture
def drawn(monkeypatch):
    """The figures the illustrations draw, kept open instead of being written."""
    figures: dict[str, plt.Figure] = {}

    def keep(fig, _out_dir, filename):
        figures[filename] = fig
        return filename

    monkeypatch.setattr(illustrations, "_save", keep)
    monkeypatch.setattr(
        illustrations, "_observed_ages", lambda: np.repeat(np.arange(12.0, 100.0, 4.0), 3)
    )
    yield figures
    for fig in figures.values():
        plt.close(fig)


def test_the_anchoring_figure_does_not_level_off_words_understood(drawn, tmp_path):
    """VG10 levels off the spoken share only, so this trend keeps rising."""
    illustrations.build_gp_anchoring(str(tmp_path), n_draws=2, n_grid=20)
    (line,) = (
        line
        for line in drawn["gp_anchoring_vg10"].axes[0].get_lines()
        if line.get_label() == "Median trend"
    )
    ages, words = (np.asarray(values, dtype=float) for values in line.get_data())

    anchors = tuple(float(age) for age in MODEL_REGISTRY["vg10"].slope_anchors)
    logits = np.log(words / (illustrations.N_TRIALS - words))
    slope = np.polyfit(ages, logits, 1)
    assert ages[-1] > anchors[1]
    np.testing.assert_allclose(words, illustrations.N_TRIALS * expit(np.polyval(slope, ages)))


def test_the_illustrations_take_their_colours_from_the_shared_styles(drawn, tmp_path):
    illustrations.write_intro_illustrations(str(tmp_path))
    illustrations.write_prior_illustrations(str(tmp_path), n_draws=2)
    allowed = {
        to_hex(colour)
        for colour in (
            *plot_styles.CHART_COLOURS,
            plot_styles.TEXT_COLOUR,
            plot_styles.MUTED_TEXT_COLOUR,
            plot_styles.LINE_COLOUR,
        )
    }
    used = {
        to_hex(artist.get_color())
        for fig in drawn.values()
        for ax in fig.axes
        for artist in (*ax.get_lines(), *ax.texts)
    }
    used |= {
        to_hex(patch.get_facecolor()) for fig in drawn.values() for ax in fig.axes for patch in ax.patches
    }
    assert used - {"#ffffff"} <= allowed
