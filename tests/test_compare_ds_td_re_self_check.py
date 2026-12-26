# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check the comparison calculations and the plots drawn from their summaries."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

SCRIPT = Path(__file__).parents[1] / "scripts" / "compare_ds_td_re.py"


@pytest.fixture
def comparison():
    spec = importlib.util.spec_from_file_location("compare_ds_td_re_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_comparison_calculations_match_their_reference_values(comparison, capsys):
    comparison._verify()
    assert "self-check OK" in capsys.readouterr().out


def test_outcome_panels_use_the_correct_summary_columns(comparison, monkeypatch):
    ages = np.array([12, 18])

    def summaries(**values):
        return comparison._merge(
            ages,
            "age_months",
            **{
                key: comparison.C.summarise_draws(np.full((5, 2), value), ages)
                for key, value in values.items()
            },
        )

    panels = {}

    def capture(name, _setup, draw):
        ax = Figure().subplots()
        draw(ax)
        panels[name.removeprefix("ds_td_spoken_re_")] = [
            line.get_ydata()[0] for line in ax.lines if "median" in line.get_label()
        ]

    monkeypatch.setattr(comparison, "_save_single", capture)
    comparison._plot_outcome(
        "spoken",
        "vg11",
        summaries(TD=100, DS=50),
        summaries(TD=12, DS=6),
        comparison.C.summarise_draws(np.full((5, 2), 8), np.array([50, 100]), "words"),
        summaries(sdY_TD=30, sdY_DS=20, dsdY=10, phi_TD=4, phi_DS=3),
        summaries(tau_TD=1.2, tau_DS=0.9, sdchild_TD=25, sdchild_DS=15),
    )
    assert panels == {
        "expected_words": [100, 50],
        "learning_rate": [12, 6],
        "attainment_delay": [8],
        "spread": [30, 20],
        "spread_contrast": [10],
        "overdispersion": [4, 3],
        "subject_tau": [1.2, 0.9],
        "subject_spread": [25, 15],
    }
