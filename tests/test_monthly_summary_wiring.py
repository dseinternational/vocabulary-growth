# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check each engine's monthly-summary calls with its actual sample class.

Helper-only tests would miss references to fields an engine does not supply.
"""

import inspect
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import vocab_growth.models.common as common
import vocab_growth.models.common_bivariate as cb
import vocab_growth.models.common_joint_modality as cj
import vocab_growth.models.common_trivariate as ct

N_SAMPLES = 64
N_PLOT = 500


def _grid():
    rng = np.random.default_rng(11)
    X_plot = np.linspace(11.0, 86.0, N_PLOT)
    p = 1.0 / (1.0 + np.exp(-(X_plot - 45.0) / 12.0))
    p_plot = np.repeat(p[:, None], N_SAMPLES, axis=1)
    y_plot = rng.binomial(810, np.clip(p_plot, 1e-6, 1 - 1e-6))
    return X_plot, p_plot, y_plot


def test_emit_monthly_summary_writes_table_and_figure(tmp_path):
    X_plot, p_plot, y_plot = _grid()
    monthly = common.emit_monthly_summary(
        output_dir=str(tmp_path),
        X_plot=X_plot,
        p_plot=p_plot,
        y_plot=y_plot,
        X_obs=pd.Series([12.0, 12.0, 24.0]),
        n_trials=810,
        ci_prob=0.89,
        suffix="u",
        outcome_label="words understood",
        y_label="Predicted words understood",
    )
    written = {path.name for path in tmp_path.iterdir()}
    assert "posterior_summary_monthly_u.csv" in written
    assert "expected_counts_by_month_u.png" in written
    assert "expected_counts_by_month_u.svg" in written
    # The figure gets no sidecar CSV: it is drawn from the frame already written
    # under the canonical name, so a sidecar would be a byte-identical second
    # copy of it under a second name.
    assert "expected_counts_by_month_u.csv" not in written
    reloaded = pd.read_csv(tmp_path / "posterior_summary_monthly_u.csv")
    assert len(reloaded) == len(monthly)
    assert reloaded["age_months"].tolist() == monthly["age_months"].tolist()


def test_emit_monthly_summary_handles_absent_predictive_draws(tmp_path):
    X_plot, p_plot, _ = _grid()
    common.emit_monthly_summary(
        output_dir=str(tmp_path),
        X_plot=X_plot,
        p_plot=p_plot,
        y_plot=None,
        X_obs=pd.Series([12.0]),
        n_trials=810,
        ci_prob=0.89,
        suffix="sign",
        outcome_label="words signed",
        y_label="Expected words signed",
    )
    assert (tmp_path / "posterior_summary_monthly_sign.csv").exists()
    assert (tmp_path / "expected_counts_by_month_sign.png").exists()


@pytest.mark.parametrize(("suffix", "colour"), [("u", "C0"), ("s", "C1"), ("sign", "C2"), (None, "C0")])
def test_the_monthly_figure_uses_the_colour_of_its_outcome(tmp_path, suffix, colour):
    X_plot, p_plot, y_plot = _grid()
    plots: dict = {}
    common.emit_monthly_summary(
        output_dir=str(tmp_path), X_plot=X_plot, p_plot=p_plot, y_plot=y_plot,
        X_obs=pd.Series([12.0]), n_trials=810, ci_prob=0.89, suffix=suffix, plots=plots,
    )
    (figure,) = plots.values()
    assert figure.axes[0].lines[0].get_color() == colour


@pytest.mark.parametrize(
    "helper, samples_class, outcomes",
    [
        (cb._run_bivariate_outcome_plots, cb.BivariateModelSamples, ("u", "s")),
        (ct._run_trivariate_outcome_plots, ct.TrivariateModelSamples, ("u", "s", "sign")),
    ],
)
def test_outcome_plot_helpers_accept_the_p_plot_argument(helper, samples_class, outcomes):
    """The shared helpers must take p_plot, and the samples must supply it.

    Guards the two halves of the wiring separately: the helper's signature, and
    the existence of the ``p_<outcome>_plot`` field each call site reads.
    """
    assert "p_plot" in inspect.signature(helper).parameters
    fields = set(samples_class.__dataclass_fields__)
    for outcome in outcomes:
        assert f"p_{outcome}_plot" in fields
        assert f"y_{outcome}_plot" in fields


@pytest.mark.parametrize("helper", [cb._run_bivariate_outcome_plots, ct._run_trivariate_outcome_plots])
def test_outcome_plot_helpers_leave_no_figure_open(helper, tmp_path):
    """One process can report many models, and pyplot keeps every open figure."""
    X_plot, p_plot, y_plot = _grid()
    ages = np.array([12.0, 24.0, 48.0])
    at_ages = [int(np.argmin(np.abs(X_plot - age))) for age in ages]
    kappa = np.full_like(p_plot, 20.0)
    opened = plt.get_fignums()
    helper(
        SimpleNamespace(X_plot=X_plot, X_query=ages), y_plot, y_plot[at_ages],
        np.log(p_plot / (1 - p_plot)), p_plot, kappa, kappa[at_ages],
        pd.Series([12.0, 24.0]), pd.Series([5, 100]), n_trials=810, ci_prob=0.89,
        interval_kind="eti", output_dir=str(tmp_path), suffix="u",
        outcome_label="Words understood", y_label="Words understood",
    )
    assert (tmp_path / "posterior_predictive_count_distributions_u.csv").exists()
    assert plt.get_fignums() == opened


def test_joint_engine_reads_only_fields_its_samples_have():
    """The joint engine's monthly block must not name a sample field it lacks.

    It has no ``y_*_plot``, which is why it passes ``y_plot=None``; it does need
    ``p_u_plot``, ``q_plot`` and ``r_plot``.
    """
    fields = set(cj.JointModelSamples.__dataclass_fields__)
    assert {"X_plot", "p_u_plot", "q_plot", "r_plot"} <= fields
    assert not [name for name in fields if name.startswith("y_") and name.endswith("_plot")]


def test_n_obs_counts_only_the_administrations_observing_that_outcome(tmp_path):
    """Count administrations that observe the selected outcome."""
    X_plot, p_plot, y_plot = _grid()
    frame = pd.DataFrame(
        {
            "age": [12.0, 12.0, 12.0, 24.0, 24.0],
            "understood": [10.0, 20.0, 30.0, 40.0, 50.0],
            "signed": [1.0, np.nan, np.nan, 2.0, np.nan],
        }
    )

    understood = common.emit_monthly_summary(
        output_dir=str(tmp_path),
        X_plot=X_plot,
        p_plot=p_plot,
        y_plot=y_plot,
        X_obs=frame.loc[frame["understood"].notna(), "age"],
        n_trials=810,
        ci_prob=0.89,
        suffix="u",
        outcome_label="words understood",
    )
    signed = common.emit_monthly_summary(
        output_dir=str(tmp_path),
        X_plot=X_plot,
        p_plot=p_plot,
        y_plot=None,
        X_obs=frame.loc[frame["signed"].notna(), "age"],
        n_trials=810,
        ci_prob=0.89,
        suffix="sign",
        outcome_label="words signed",
    )

    assert understood.set_index("age_months")["n_obs"].loc[12] == 3
    assert signed.set_index("age_months")["n_obs"].loc[12] == 1
    # The sparser outcome must not inherit the denser one's coverage.
    assert int(signed["n_obs"].sum()) == 2
    assert int(understood["n_obs"].sum()) == 5


def test_weighted_monthly_tables_report_observations_per_outcome(tmp_path):
    frame = pd.DataFrame({
        "age": [12.0, 12.0, 13.0],
        "study_code": [0, 0, 0],
        "understood": [20, np.nan, 25],
        "spoken": [np.nan, 2, np.nan],
    })
    ages = np.array([12.0, 13.0])
    half = np.full((2, 4), 0.5)
    marginals = SimpleNamespace(ages=ages, frame=frame, weighted_u=half, weighted_s=half)
    context = SimpleNamespace(
        analysis_df=frame,
        reporting=SimpleNamespace(ci_prob=0.89, interval_kind="eti", output_dir=tmp_path),
        dataframes={},
    )
    tables = cb.write_weighted_monthly_summaries(context, marginals, 810)
    assert tables["u"]["n_obs"].tolist() == [1, 1]
    assert tables["s"]["n_obs"].tolist() == [1, 0]

# --------------------------------------------------------------------------
# No engine may rely on the emitter's interval-kind default
# --------------------------------------------------------------------------

_ENGINE_MODULES_WITH_MONTHLY = (common, cb, ct, cj)


@pytest.mark.parametrize(
    "module", _ENGINE_MODULES_WITH_MONTHLY, ids=lambda m: m.__name__.rpartition(".")[2]
)
def test_every_emit_monthly_summary_call_passes_interval_kind(module):
    """Require every engine to pass its reporting interval policy explicitly."""
    import ast

    tree = ast.parse(inspect.getsource(module))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "emit_monthly_summary"
    ]
    assert calls, f"{module.__name__} does not call emit_monthly_summary"
    for call in calls:
        passed = {kw.arg for kw in call.keywords if kw.arg}
        assert "interval_kind" in passed, (
            f"{module.__name__}:{call.lineno} calls emit_monthly_summary without "
            "interval_kind, so it silently takes the \"eti\" default"
        )

