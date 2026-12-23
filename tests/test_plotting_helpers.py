# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

import os
import types

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from vocab_growth import plotting
from vocab_growth.plotting import (
    _maybe_savgol,
    _resolve_savgol_window_length,
    plot_comprehension_production_gap,
    plot_posterior_kappa,
    plot_posterior_predictive_count_distributions_by_query_age,
    plot_posterior_predictive_pmf,
    plot_production_rate,
    ppc_count_distribution_gallery,
)


def _ratio_gap_samples(n_plot: int = 20, n_draws: int = 50):
    """Duck-typed stand-in for Bivariate/Trivariate model samples."""
    rng = np.random.default_rng(0)
    return types.SimpleNamespace(
        X_plot=np.linspace(8.0, 36.0, n_plot),
        q_plot=rng.uniform(0.0, 1.0, size=(n_plot, n_draws)),
        p_u_plot=rng.uniform(0.3, 0.6, size=(n_plot, n_draws)),
        p_s_plot=rng.uniform(0.0, 0.3, size=(n_plot, n_draws)),
    )


def test_plot_production_rate_returns_figure_and_writes_files(tmp_path):
    fig = plot_production_rate(
        _ratio_gap_samples(), output_dir=str(tmp_path), filename="prod"
    )
    assert isinstance(fig, Figure)
    for ext in ("png", "svg", "csv"):
        assert os.path.exists(os.path.join(str(tmp_path), f"prod.{ext}"))


def test_plot_comprehension_production_gap_returns_figure_and_writes_files(tmp_path):
    fig = plot_comprehension_production_gap(
        _ratio_gap_samples(), n_trials=800, output_dir=str(tmp_path), filename="gap"
    )
    assert isinstance(fig, Figure)
    for ext in ("png", "svg", "csv"):
        assert os.path.exists(os.path.join(str(tmp_path), f"gap.{ext}"))


def test_predictive_histogram_shows_counts_at_the_checklist_ceiling():
    fig, ax = plt.subplots()
    plotting._draw_ppc_count_distribution(ax, 12, np.full(10, 810), 810, 5, 0.89, "eti", 810)
    plt.close(fig)
    last_bin = ax.patches[-1]
    left, right = ax.get_xlim()
    assert last_bin.get_height() == 1.0
    assert left <= last_bin.get_x() < 810 < last_bin.get_x() + last_bin.get_width() <= right


def test_plot_posterior_predictive_pmf_does_not_fold_tails_into_endpoints(tmp_path):
    draws = np.array([0] * 5 + [1] * 495 + [2] * 495 + [10] * 5)
    plot_posterior_predictive_pmf(
        X_query=np.array([12.0]),
        y_query=draws.reshape(1, -1),
        n_trials=10,
        output_dir=str(tmp_path),
        filename="pmf",
    )

    pmf = pd.read_csv(tmp_path / "pmf.csv")
    assert pmf["word_count"].tolist() == [1, 2]
    np.testing.assert_allclose(pmf["pmf_12m"].to_numpy(), [0.495, 0.495])


def test_plot_posterior_predictive_pmf_uses_exact_query_draws(tmp_path):
    # Two query ages with distinct predictive distributions: each column must
    # come from its own age's draws, not from a nearest-grid substitute (#234).
    y_query = np.vstack(
        [
            np.array([1] * 500 + [2] * 500),
            np.array([7] * 500 + [8] * 500),
        ]
    )
    plot_posterior_predictive_pmf(
        X_query=np.array([12.0, 24.0]),
        y_query=y_query,
        n_trials=10,
        output_dir=str(tmp_path),
        filename="pmf_exact",
    )
    pmf = pd.read_csv(tmp_path / "pmf_exact.csv")
    assert {"pmf_12m", "pmf_24m"} <= set(pmf.columns)
    twelve = pmf.set_index("word_count")["pmf_12m"]
    twenty_four = pmf.set_index("word_count")["pmf_24m"]
    assert twelve.loc[1] == pytest.approx(0.5)
    assert twelve.loc[7] == pytest.approx(0.0)
    assert twenty_four.loc[7] == pytest.approx(0.5)
    assert twenty_four.loc[1] == pytest.approx(0.0)


def test_plot_posterior_kappa_reports_hdi_not_equal_tailed_interval():
    kappa = np.array([[1.0, 2.0, 3.0, 4.0, 100.0]])
    _fig, df_plot, df_query = plot_posterior_kappa(
        X_plot=np.array([12.0]),
        kappa_plot=kappa,
        X_query=np.array([12.0]),
        kappa_query=kappa,
        n_trials=800,
        ci_prob=0.60,
        interval_kind="hdi",
    )

    # The 60% HDI excludes the far outlier; the equal-tailed 60% upper bound would
    # be much larger for this deliberately skewed sample.
    assert df_plot.loc[0, "kappa_ci_hi"] < 10.0
    assert df_query.loc[0, "kappa_ci_hi"] < 10.0


@pytest.mark.parametrize("n", [5, 7, 15, 21, 100])
def test_resolve_window_is_valid(n):
    polyorder = 3
    wl = _resolve_savgol_window_length(n, window_length=None, polyorder=polyorder)
    assert wl % 2 == 1          # odd
    assert wl <= n              # fits the data
    assert wl > polyorder       # valid for savgol


def test_resolve_window_raises_when_polyorder_too_high_for_n():
    # n=4 cannot accommodate a cubic (needs an odd window > 3, i.e. >= 5 > n).
    with pytest.raises(ValueError):
        _resolve_savgol_window_length(4, window_length=None, polyorder=3)


def test_resolve_window_even_is_made_odd():
    wl = _resolve_savgol_window_length(50, window_length=20, polyorder=3)
    assert wl % 2 == 1
    assert wl <= 20


def test_resolve_window_below_polyorder_is_bumped():
    # Requesting a window <= polyorder must be raised to a valid odd value.
    wl = _resolve_savgol_window_length(50, window_length=2, polyorder=3)
    assert wl > 3
    assert wl % 2 == 1


def test_resolve_window_too_few_points_raises():
    with pytest.raises(ValueError):
        _resolve_savgol_window_length(2, window_length=None, polyorder=3)


def test_maybe_savgol_passthrough_when_disabled():
    y = np.array([1.0, 5.0, 2.0, 8.0, 3.0])
    out = _maybe_savgol(y, smooth=False, window_length=None, polyorder=2)
    np.testing.assert_array_equal(out, y)
    # The returned array is always float (the smoothing path returns floats too).
    assert out.dtype == float


def test_count_distributions_writes_individual_files_and_csv_not_combined(tmp_path):
    # issue #123: one figure is written per query age, with one summary table.
    rng = np.random.default_rng(0)
    X_query = np.array([12.0, 24.0])
    y_query = rng.integers(0, 800, size=(2, 200))
    opened = plt.get_fignums()
    plot_posterior_predictive_count_distributions_by_query_age(
        X_query=X_query,
        y_query=y_query,
        n_trials=800,
        output_dir=str(tmp_path),
        filename="ppc",
    )
    assert plt.get_fignums() == opened
    assert os.path.exists(os.path.join(str(tmp_path), "ppc.csv"))
    for ext in ("png", "svg"):
        assert not os.path.exists(os.path.join(str(tmp_path), f"ppc.{ext}"))
    # one figure per query age
    for age in (12, 24):
        for ext in ("png", "svg"):
            assert os.path.exists(os.path.join(str(tmp_path), f"ppc_{age}m.{ext}"))


def test_ppc_gallery_emits_layout_of_individual_files_sorted_by_age(tmp_path, capsys):
    for age in (24, 12, 36):  # created out of order; helper must sort
        (tmp_path / f"ppc_{age}m.png").write_bytes(b"")
    ppc_count_distribution_gallery("ppc", directory=str(tmp_path))
    out = capsys.readouterr().out
    assert "layout-ncol=2" in out
    assert out.index("ppc_12m.png") < out.index("ppc_24m.png") < out.index("ppc_36m.png")
    assert out.count(".lightbox") == 3
    assert "12 months" in out


def test_ppc_gallery_falls_back_to_combined_figure(tmp_path, capsys):
    (tmp_path / "ppc.png").write_bytes(b"")  # only the combined grid exists (pre re-fit)
    ppc_count_distribution_gallery("ppc", directory=str(tmp_path))
    out = capsys.readouterr().out
    assert "layout-ncol" not in out
    assert "ppc.png" in out
    assert ".lightbox" in out


def test_ppc_gallery_prints_nothing_when_no_files(tmp_path, capsys):
    ppc_count_distribution_gallery("ppc", directory=str(tmp_path))
    assert capsys.readouterr().out.strip() == ""


def test_expected_learning_rate_writes_a_draw_wise_peak_table(tmp_path):
    from vocab_growth.plotting import plot_expected_learning_rate

    rng = np.random.default_rng(5)
    x = np.linspace(12.0, 60.0, 25)
    # Latent trajectories whose derivative peaks mid-range, with draw-to-draw
    # jitter in the peak location.
    centres = rng.normal(36.0, 3.0, size=200)
    f_plot = np.stack(
        [4.0 / (1.0 + np.exp(-(x - c) / 6.0)) - 4.0 for c in centres], axis=1
    )
    plot_expected_learning_rate(
        x,
        f_plot,
        n_trials=810,
        output_dir=str(tmp_path),
        filename="expected_learning_rate",
    )

    peak = pd.read_csv(tmp_path / "expected_learning_rate_peak.csv")
    row = peak.iloc[0]
    assert not row["median_curve_peak_at_boundary"]
    # The count-scale rate is 810 * p(1-p) * df/dx, which peaks to the right of
    # the latent midpoint here; interior and near the jittered centres is what
    # matters, not the latent midpoint itself.
    assert 30.0 < row["peak_age_median_months"] < 54.0
    assert row["peak_age_ci_lo_months"] <= row["peak_age_median_months"]
    assert row["peak_age_ci_hi_months"] >= row["peak_age_median_months"]
    assert 0.0 <= row["boundary_draw_share"] < 0.2


def test_expected_learning_rate_smoothed_writes_no_duplicate_peak_table(tmp_path):
    from vocab_growth.plotting import plot_expected_learning_rate

    x = np.linspace(12.0, 60.0, 25)
    f_plot = np.tile((x / 60.0) - 1.0, (50, 1)).T
    plot_expected_learning_rate(
        x,
        f_plot,
        n_trials=810,
        smooth=True,
        output_dir=str(tmp_path),
        filename="expected_learning_rate_smoothed",
    )
    assert not os.path.exists(tmp_path / "expected_learning_rate_smoothed_peak.csv")


def test_posterior_kappa_writes_a_draw_wise_endpoint_contrast(tmp_path):
    # kappa falls with age in every draw, so the variance-inflation factor
    # rises: P(widens) must be 1 and the ratio interval must sit above 1.
    rng = np.random.default_rng(9)
    n_draws = 300
    kappa_young = rng.uniform(40.0, 60.0, size=n_draws)
    kappa_old = rng.uniform(4.0, 8.0, size=n_draws)
    kappa_mid = (kappa_young + kappa_old) / 2.0
    kappa = np.vstack([kappa_young, kappa_mid, kappa_old])

    plot_posterior_kappa(
        X_plot=np.array([12.0, 48.0, 84.0]),
        kappa_plot=kappa,
        X_query=np.array([12.0, 84.0]),
        kappa_query=kappa[[0, 2], :],
        n_trials=810,
        output_dir=str(tmp_path),
        filename="posterior_kappa",
    )

    trend = pd.read_csv(tmp_path / "posterior_kappa_trend.csv")
    row = trend.iloc[0]
    assert row["age_young_months"] == 12.0
    assert row["age_old_months"] == 84.0
    assert row["p_widens"] == 1.0
    assert row["vif_ratio_ci_lo"] > 1.0
    assert row["vif_old_median"] > row["vif_young_median"]


def test_closing_new_figures_leaves_earlier_figures_open():
    earlier = plt.figure()

    @plotting.closing_new_figures()
    def draw():
        return plt.figure()

    try:
        kept = draw()
        assert plt.fignum_exists(earlier.number)
        assert not plt.fignum_exists(kept.number)
    finally:
        plt.close(earlier)
