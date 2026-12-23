# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check that the DS/TD level contrasts read both populations over reported ages."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from vocab_growth import comparison as C


def _load(name: str):
    path = Path(__file__).parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


RE = _load("compare_ds_td_re")

N_DRAW = 40


@pytest.fixture
def vg20_like(monkeypatch):
    """A VG20-shaped posterior whose curves keep rising past every reporting limit."""
    ages = np.linspace(8.0, 115.0, 215)
    offset = np.random.default_rng(3).uniform(-0.03, 0.03, size=(N_DRAW, 1))
    arrays = {
        "p_u_plot": np.clip(0.02 + 0.0085 * (ages - 8.0) + offset, 0.001, 0.98),
        "q_plot": np.clip(0.02 + 0.0085 * (ages - 8.0) + offset, 0.001, 0.98),
        "kappa_u_plot": np.full((N_DRAW, ages.size), 20.0),
        "kappa_s_plot": np.full((N_DRAW, ages.size), 12.0),
    }
    scalars = {"tau_subj_u": 0.8, "tau_subj_q": 1.1, "rho_uq": 0.3}

    def fake(path, names, scalar_names=()):
        return (
            ages,
            [
                arrays["p_u_plot"] * arrays["q_plot"] if n == "p_s_plot" else arrays[n]
                for n in names
            ],
            {name: np.full(N_DRAW, scalars[name]) for name in scalar_names},
        )

    monkeypatch.setattr(C, "_load_reshaped_draws", fake)
    monkeypatch.setattr(C, "plot_ages", lambda key: ages)


def _reached(outcome):
    """Share of draws reaching each level, for the delay and for the spread."""
    ages, p, _, n = C.load_outcome_trajectory("vg20", outcome)
    delay = np.column_stack([C.first_crossing_age(p * n, ages, v) for v in RE.N_GRID])
    spread = RE._total_spread_at_level("vg20", outcome, np.arange(N_DRAW))
    return np.isfinite(delay), np.isfinite(spread)


@pytest.mark.parametrize("outcome", ["understood", "spoken"])
def test_total_spread_covers_the_same_levels_as_the_attainment_delay(vg20_like, outcome):
    """A level reached only beyond the reporting age limit has no spread to report."""
    delay, spread = _reached(outcome)
    assert delay.any() and not delay.all(), "the limit must fall within the level grid"
    np.testing.assert_array_equal(spread.mean(axis=0), delay.mean(axis=0))


def test_a_limit_between_grid_points_is_read_at_the_limit(vg20_like, monkeypatch):
    """Levels reached in the last part-month before the limit are kept, later ones are not."""
    monkeypatch.setattr(C.reporting_ages, "max_age_for", lambda *a: 50.5)
    ages, p, _, n = C.load_outcome_trajectory("vg20", "understood")
    assert ages[-1] == 50.5
    # Each draw's count at the limit and halfway through the last part-month.
    at_limit = p[:, -1] * n
    inside = C.evaluate_at_ages(p * n, ages, np.full(N_DRAW, 50.25))
    monkeypatch.setattr(RE, "N_GRID", np.array([inside[0], at_limit[0] + 0.5]))
    spread = RE._total_spread_at_level("vg20", "understood", np.array([0]))
    assert np.isfinite(spread[0, 0])
    assert np.isnan(spread[0, 1])


def _requested(monkeypatch, *arguments):
    """The comparisons ``main`` runs for these command-line arguments."""
    ran = []
    monkeypatch.setattr(RE.env, "preflight_disk", lambda *args, **kwargs: None)
    monkeypatch.setattr(RE, "run_outcome", lambda name, *, allow_stale: ran.append((name, allow_stale)))
    monkeypatch.setattr(
        RE, "run_comprehension_matched",
        lambda ds, td, *, allow_stale: ran.append((f"comprehension {ds} {td}", allow_stale)),
    )
    monkeypatch.setattr(sys, "argv", ["compare_ds_td_re.py", *arguments])
    RE.main()
    return ran


def test_command_line_selects_the_comparisons(monkeypatch):
    assert _requested(monkeypatch) == [("spoken", False), ("understood", False)]
    assert _requested(
        monkeypatch, "spoken", "comprehension", "--td-joint", "vg13", "--allow-stale-fit"
    ) == [("spoken", True), ("comprehension vg20 vg13", True)]


@pytest.mark.parametrize("argument", ["--allow-stale-fits", "signed", "--td-joint=vg13:window-22"])
def test_command_line_rejects_what_it_cannot_run(monkeypatch, argument):
    with pytest.raises(SystemExit):
        _requested(monkeypatch, argument)
