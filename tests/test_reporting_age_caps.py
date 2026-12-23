# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check outcome-specific caps in plot functions and reporting call sites.

Apply age caps before transforming age into expected vocabulary. CSVs with
several outcomes need one shared age column and missing values after each
series' own cap.
"""

import ast
import inspect
import pathlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection

from vocab_growth.models import common_bivariate, common_trivariate

# Call sites that must pass ``max_age_months``. Keyed by the module under test,
# each entry is the plot function's name as called inside the reporting pipeline.
CAPPED_BIVARIATE_CALLS = [
    "plot_production_rate",
    "plot_production_rate_by_understood",
    "plot_production_rate_predictive",
    "plot_comprehension_production_gap",
    "plot_understood_vs_spoken",
    "plot_understood_vs_spoken_predictive",
]

CAPPED_TRIVARIATE_CALLS = [
    "plot_production_rate",
    "plot_signed_rate",
    "plot_sign_speech_crossover",
    "plot_comprehension_production_gap",
]

# Match each plot to its quantity's cap. Ratios involving comprehension and
# signing need the tighter of both caps. Shared pipelines pass named cap locals;
# bivariate pipelines pass their single comprehension cap directly.

#
# Values: ("attr", name) for an attribute access, ("name", name) for a local.
EXPECTED_CAP = {
    (common_bivariate, "plot_production_rate"): ("attr", "report_max_age_understood"),
    (common_bivariate, "plot_production_rate_by_understood"): ("attr", "report_max_age_understood"),
    (common_bivariate, "plot_production_rate_predictive"): ("attr", "report_max_age_understood"),
    (common_bivariate, "plot_comprehension_production_gap"): ("attr", "report_max_age_understood"),
    (common_bivariate, "plot_understood_vs_spoken"): ("attr", "report_max_age_understood"),
    (common_bivariate, "plot_understood_vs_spoken_predictive"): ("attr", "report_max_age_understood"),
    (common_trivariate, "plot_production_rate"): ("name", "ratio_cap"),
    (common_trivariate, "plot_comprehension_production_gap"): ("name", "ratio_cap"),
    (common_trivariate, "plot_signed_rate"): ("name", "sign_ratio_cap"),
    (common_trivariate, "plot_sign_speech_crossover"): ("name", "sign_ratio_cap"),
}


def _call_sites(module, func_name):
    """Every ast.Call to ``func_name`` in ``module``'s source."""
    tree = ast.parse(pathlib.Path(inspect.getfile(module)).read_text())
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)
        if name == func_name:
            out.append(node)
    return out


@pytest.mark.parametrize(
    ("module", "func_name"),
    [(common_bivariate, n) for n in CAPPED_BIVARIATE_CALLS]
    + [(common_trivariate, n) for n in CAPPED_TRIVARIATE_CALLS],
)
def test_reporting_pipeline_passes_the_age_cap(module, func_name):
    calls = _call_sites(module, func_name)
    assert calls, f"no call to {func_name} found in {module.__name__}"
    for call in calls:
        kwargs = {kw.arg for kw in call.keywords}
        assert "max_age_months" in kwargs, (
            f"{module.__name__} calls {func_name} without max_age_months "
            f"(line {call.lineno}). Comprehension- and sign-derived plots must "
            "stop where their evidence stops; see this module's docstring."
        )


@pytest.mark.parametrize(
    ("module", "func_name"),
    [(common_bivariate, n) for n in CAPPED_BIVARIATE_CALLS]
    + [(common_trivariate, n) for n in CAPPED_TRIVARIATE_CALLS],
)
def test_each_call_site_passes_the_cap_for_its_own_outcome(module, func_name):
    """Pass the cap for the plotted quantity, including both outcomes for ratios."""
    kind, expected = EXPECTED_CAP[(module, func_name)]
    for call in _call_sites(module, func_name):
        kw = next(k for k in call.keywords if k.arg == "max_age_months")
        if kind == "attr":
            actual = getattr(kw.value, "attr", None)
        else:
            actual = kw.value.id if isinstance(kw.value, ast.Name) else None
        assert actual == expected, (
            f"{module.__name__} calls {func_name} with max_age_months="
            f"...{actual} (line {call.lineno}), expected {expected}. A plot must be "
            "trimmed by its own quantity's reporting cap, not another's."
        )


@pytest.mark.parametrize(
    ("module", "func_name"),
    [(common_bivariate, n) for n in CAPPED_BIVARIATE_CALLS]
    + [(common_trivariate, n) for n in CAPPED_TRIVARIATE_CALLS],
)
def test_capped_plot_functions_accept_the_parameter(module, func_name):
    """The call sites above are only meaningful if the parameter exists."""
    fn = getattr(module, func_name)
    params = inspect.signature(fn).parameters
    assert "max_age_months" in params, f"{func_name} has no max_age_months parameter"
    assert params["max_age_months"].default is None, (
        f"{func_name}'s max_age_months must default to None so an uncapped model "
        "(report_max_age_understood is None) keeps the full grid."
    )


def test_the_cap_actually_truncates_a_reparameterised_axis(tmp_path):
    """Trim by age before transforming the axis to expected comprehension."""
    import pandas as pd

    rng = np.random.default_rng(0)
    n_plot, n_samples, n_trials = 120, 40, 810
    X_plot = np.linspace(8.0, 115.0, n_plot)
    # p_u rises monotonically with age, so words-understood is monotone in age.
    base_u = np.linspace(0.01, 0.85, n_plot)[:, None]
    p_u_plot = np.clip(base_u + rng.normal(0, 0.005, (n_plot, n_samples)), 1e-4, 0.999)
    q_plot = np.clip(
        np.linspace(0.02, 0.9, n_plot)[:, None]
        + rng.normal(0, 0.005, (n_plot, n_samples)),
        1e-4,
        0.999,
    )

    class _Samples:
        pass

    s = _Samples()
    s.X_plot = X_plot
    s.p_u_plot = p_u_plot
    s.q_plot = q_plot

    cap = 72.0
    common_bivariate.plot_production_rate_by_understood(
        s,
        n_trials=n_trials,
        output_dir=str(tmp_path),
        filename="capped",
        max_age_months=cap,
    )
    capped = pd.read_csv(tmp_path / "capped.csv")

    common_bivariate.plot_production_rate_by_understood(
        s, n_trials=n_trials, output_dir=str(tmp_path), filename="uncapped"
    )
    uncapped = pd.read_csv(tmp_path / "uncapped.csv")

    n_expected = int((X_plot <= cap).sum())
    assert len(capped) == n_expected
    assert len(uncapped) == n_plot
    assert len(capped) < len(uncapped)

    # The truncation must happen in age, so the capped curve's last x is the
    # expected comprehension *at the cap* -- not merely a shorter tail.
    expected_last_x = float(np.median(p_u_plot[n_expected - 1, :]) * n_trials)
    assert capped["words_understood"].iloc[-1] == pytest.approx(expected_last_x)
    assert uncapped["words_understood"].max() > capped["words_understood"].max()


def test_modality_trajectory_csv_shares_one_age_grid(tmp_path):
    """Keep one age column and mask each series after its own cap."""
    import types

    import numpy as np
    import pandas as pd

    from vocab_growth.models import common_trivariate as ct

    ages = np.arange(8.0, 116.0, 1.0)
    n_draws = 40
    rng = np.random.default_rng(0)

    def grid():
        return rng.uniform(0.05, 0.5, size=(ages.size, n_draws))

    samples = types.SimpleNamespace(
        X_plot=ages,
        p_u_plot=grid(),
        p_s_plot=grid(),
        p_sign_plot=grid(),
        p_any_plot=grid(),
    )

    ct.plot_modality_trajectories(
        samples,
        n_trials=810,
        output_dir=str(tmp_path),
        filename="modality_trajectories",
        max_age_months_understood=72,
        max_age_months_spoken=90,
        max_age_months_signed=84,
        # p_any's cap is explicit since #238: the call site passes
        # reporting_ages.max_age_for_sign_ratio (tighter of comprehension and
        # signing), rather than the function deriving min(spoken, signed).
        max_age_months_any=72,
    )

    frame = pd.read_csv(tmp_path / "modality_trajectories.csv")
    # One shared age column, trimmed to the WIDEST cap -- ``joint_trajectory``'s
    # convention. The file then carries no row that no series reports on, and no
    # column implying a series was reported where it was not.
    widest = 90
    assert frame.age_months.max() == widest
    assert len(frame) == int((ages <= widest).sum()), "one row per in-range grid age"

    caps = {
        "understood_median": 72,
        "spoken_median": 90,
        "signed_median": 84,
        "any_median": 72,
        "any_ci_lo": 72,
        "any_ci_hi": 72,
    }
    for column, cap in caps.items():
        inside = frame.loc[frame.age_months <= cap, column]
        outside = frame.loc[frame.age_months > cap, column]
        assert inside.notna().all(), f"{column} is missing values inside its cap"
        assert outside.isna().all(), f"{column} reports past its {cap}-month cap"


def test_the_age_fan_is_retired():
    """Keep the retired population-rate fan out of the observed-count relationship plot."""
    assert not hasattr(common_bivariate, "plot_spoken_given_understood")


def _stub_samples(*, with_observed: bool):
    rng = np.random.default_rng(3)
    n_plot, n_samples = 60, 30
    X_plot = np.linspace(8.0, 72.0, n_plot)
    p_u = np.clip(np.linspace(0.02, 0.6, n_plot)[:, None] + rng.normal(0, 0.003, (n_plot, n_samples)), 1e-4, 0.999)
    q = np.clip(np.linspace(0.02, 0.8, n_plot)[:, None] + rng.normal(0, 0.003, (n_plot, n_samples)), 1e-4, 0.999)

    class _S:
        pass

    s = _S()
    s.X_plot = X_plot
    s.p_u_plot = p_u
    s.q_plot = q
    s.p_s_plot = p_u * q
    s.y_u_plot = np.round(p_u * 810)
    s.y_s_plot = np.round(p_u * q * 810)
    if with_observed:
        n_obs = 400
        s.X_obs = rng.uniform(8, 72, n_obs)
        u = rng.integers(0, 700, n_obs).astype(float)
        u[:20] = np.nan
        s.y_u_obs = u
        s.y_s_obs = np.where(np.isnan(u), np.nan, np.round(u * rng.uniform(0.05, 0.6, n_obs)))
    return s


@pytest.mark.parametrize("func", ["plot_understood_vs_spoken", "plot_production_rate_by_understood",
                                  "plot_understood_vs_spoken_predictive"])
def test_the_observed_overlay_is_optional(tmp_path, func):
    """The age-cap tests build stubs without observed counts; the overlay must not
    demand them, and must write its own CSV only when it drew something."""
    plot = getattr(common_bivariate, func)
    plot(_stub_samples(with_observed=False), n_trials=810, output_dir=str(tmp_path), filename="bare")
    assert (tmp_path / "bare.csv").exists()
    assert not (tmp_path / "bare_observed.csv").exists()

    plot(_stub_samples(with_observed=True), n_trials=810, output_dir=str(tmp_path), filename="obs")
    if func == "plot_understood_vs_spoken_predictive":
        return  # the predictive figure draws the observed points but summarises nothing
    table = pd.read_csv(tmp_path / "obs_observed.csv")
    assert list(table.columns) == ["level", "n", "median", "q25", "q75"]
    assert (table["n"] >= 10).all() and (table["q25"] <= table["median"]).all()
    if func == "plot_production_rate_by_understood":
        assert table["median"].between(0, 1).all()


def test_the_top_observed_bin_holds_a_maximum_on_its_edge():
    understood = np.array([20.0] * 10 + [100.0] * 10)
    table = common_bivariate._observed_by_level(understood, understood)
    assert table["level"].tolist() == [25.0, 125.0]
    assert table["n"].sum() == understood.size


def test_the_zero_effect_curve_is_not_called_the_median_child():
    """A product of two transformed effects is not the median child's count."""
    fig = common_bivariate.plot_understood_vs_spoken(_stub_samples(with_observed=False), n_trials=810)
    text = " ".join([fig.axes[0].get_title(), *(t.get_text() for t in fig.axes[0].get_legend().get_texts())])
    assert "Reference child" in text
    assert "median child" not in text and "population" not in text.lower()


def test_joint_trajectory_shows_observations_or_names_its_bands(tmp_path):
    samples = _stub_samples(with_observed=True)
    tables = []
    for stem, show_observed, scatters, labels in (("points", True, 2, 2), ("bands", False, 0, 6)):
        fig = common_bivariate.plot_understood_spoken_trajectory(
            samples, 810, output_dir=str(tmp_path), filename=stem,
            max_age_months_understood=40, max_age_months_spoken=60, show_observed=show_observed,
        )
        ax = fig.axes[0]
        assert sum(isinstance(c, PathCollection) for c in ax.collections) == scatters
        assert len(ax.get_legend().get_texts()) == labels
        tables.append(pd.read_csv(tmp_path / f"{stem}.csv"))
    pd.testing.assert_frame_equal(*tables)
    assert tables[0].loc[tables[0]["understood_median"].notna(), "age_months"].max() <= 40
    assert 40 < tables[0]["age_months"].max() <= 60


def test_p_any_validation_bins_every_row_it_scores(tmp_path, monkeypatch):
    """The scored window includes its upper end, so the last bin must too."""
    top = common_trivariate.P_ANY_VALIDATION_WINDOW[1]
    pd.DataFrame({
        "age": [top] * 3, "comprehension": 100, "signed_only": 10, "spoken_only": 20, "signed_spoken": 30,
    }).to_csv(tmp_path / "vocab_data_uk_02.csv", index=False)
    monkeypatch.setattr(common_trivariate.local_env, "DATA_DIR", str(tmp_path))
    X_plot = np.linspace(10.0, 72.0, 63)
    samples = SimpleNamespace(
        X_plot=X_plot, p_u_plot=np.full((63, 5), 0.5), p_any_plot=np.full((63, 5), 0.3),
    )
    ax = common_trivariate.plot_p_any_validation(samples).axes[0]
    (binned,) = [line for line in ax.lines if "binned" in line.get_label()]
    assert binned.get_xdata() == [top - 2]
    assert binned.get_ydata() == pytest.approx([0.6])


def test_administration_weights_sum_to_one_and_follow_age_coverage():
    """Weights are the studies present at each age, so a study sampled only at 60
    months gets no weight at 12 and all of it at 60."""
    frame = pd.DataFrame({"study_code": [0] * 20 + [1] * 20, "age": [12.0] * 20 + [60.0] * 20})
    X = np.array([12.0, 36.0, 60.0])
    w = common_bivariate.administration_weights(frame, X, bandwidth=3.0)
    assert np.allclose(w.sum(axis=1), 1.0)
    assert w[0, 0] > 0.999 and w[2, 1] > 0.999
    assert 0.4 < w[1, 0] < 0.6


def test_weighted_curves_reduce_to_the_reference_child_with_zero_study_effects():
    rng = np.random.default_rng(0)
    f = rng.normal(-2, 1, (5, 40))
    h = rng.normal(-1, 1, (5, 40))
    w = np.full((5, 3), 1 / 3)
    p_u, p_s = common_bivariate.weighted_population_curves(f, h, np.zeros((3, 40)), np.zeros((3, 40)), w, w)
    sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    assert np.allclose(p_u, sig(f)) and np.allclose(p_s, sig(f) * sig(h))


def test_a_study_has_no_weight_in_an_outcome_it_never_recorded():
    frame = pd.DataFrame({
        "study_code": [0] * 20 + [1] * 20, "age": [24.0] * 40, "spoken": [5.0] * 20 + [np.nan] * 20,
    })
    X = np.array([24.0])
    assert np.allclose(common_bivariate.administration_weights(frame, X), [[0.5, 0.5]])
    assert np.allclose(common_bivariate.administration_weights(frame, X, recorded=("spoken",)), [[1.0, 0.0]])
    with pytest.raises(ValueError, match="No administration recorded spoken"):
        common_bivariate.administration_weights(frame.assign(spoken=np.nan), X, recorded=("spoken",))


def test_study_fans_are_skipped_without_study_effects():
    """VG05 carries no study effects; the fan and the weighted tables must not be
    drawn from a curve the model does not have."""
    import xarray as xr

    class _Ctx:
        trace = xr.DataTree.from_dict({"posterior": xr.Dataset({"f_u_plot": (("chain", "draw", "plot_id"), np.zeros((1, 2, 3)))}),
                                       "constant_data": xr.Dataset({"X_plot": (("plot_id",), np.array([8.0, 9.0, 10.0]))})})
        analysis_df = None

    assert common_bivariate.study_marginals(_Ctx()) is None


def test_study_fans_and_weighted_tables_use_the_fitted_age_slopes(tmp_path):
    from types import SimpleNamespace

    import matplotlib.pyplot as plt
    import pandas as pd
    import xarray as xr
    from scipy.special import expit

    ages = np.arange(12.0, 25.0)
    plot_dims = ("chain", "draw", "plot_id")
    study_dims = ("chain", "draw", "study_id")
    zero = np.zeros((1, 3, 2))
    slopes = np.tile([1.0, -1.0], (1, 3, 1))
    posterior = xr.Dataset({
        "f_u_plot": (plot_dims, np.zeros((1, 3, ages.size))),
        "h_plot": (plot_dims, np.zeros((1, 3, ages.size))),
        "delta_u": (study_dims, zero),
        "delta_q": (study_dims, zero),
        "delta_u_slope": (study_dims, slopes),
        "delta_q_slope": (study_dims, -slopes),
    })
    frame = pd.DataFrame({
        "study_code": [0, 0, 1, 1], "study": ["A", "A", "B", "B"],
        "age": [12, 24, 12, 24], "understood": [12, 20, 15, 30], "spoken": [3, 6, 2, 8],
    })
    context = SimpleNamespace(
        trace=xr.DataTree.from_dict({
            "posterior": posterior, "constant_data": xr.Dataset({"X_plot": ("plot_id", ages)}),
        }),
        model_config=SimpleNamespace(slope_anchors=(10, 20)),
        reporting=SimpleNamespace(ci_prob=0.89, interval_kind="eti", output_dir=tmp_path),
        analysis_df=frame, dataframes={},
    )
    definition = SimpleNamespace(study_age_slope_sigma=0.5, gp_anchor_age_months=12, slope_anchors=(10, 20), ages_query=(24,))
    marginals = common_bivariate.study_marginals(context, definition)
    fig = common_bivariate.plot_study_fans(marginals, 810)
    try:
        lines = {line.get_label(): line.get_ydata() for line in fig.axes[0].lines}
        years = (ages - 12) / 12
        np.testing.assert_allclose(lines["A"], 810 * expit(years))
        np.testing.assert_allclose(lines["B"], 810 * expit(-years))
    finally:
        plt.close(fig)
    tables = common_bivariate.write_weighted_monthly_summaries(context, marginals, 810)
    # Both studies have the same spoken fraction because their two slopes
    # swap signs. Any study mixture must therefore give this same curve.
    expected = 810 * expit(years) * expit(-years)
    np.testing.assert_allclose(tables["s"]["Ey_median"], expected)

    from vocab_growth.comparison import load_population_trajectory_weighted

    path = tmp_path / "slope-arm.nc"
    context.trace.to_netcdf(path)
    got_ages, _, spoken = load_population_trajectory_weighted(str(path), 810, frame, definition=definition)
    np.testing.assert_equal(got_ages, ages)
    np.testing.assert_allclose(spoken, np.broadcast_to(expected, spoken.shape))


def test_study_fans_draw_a_study_only_where_it_recorded_the_outcome(tmp_path):
    """A study without an outcome has no line in that panel, and the legend names every study drawn."""
    ages = np.arange(12.0, 25.0)
    zeros, offsets = np.zeros((ages.size, 4)), np.zeros((3, 4))
    nan = np.nan
    frame = pd.DataFrame({
        "study_code": [0, 0, 1, 1, 2, 2], "study": ["both", "both", "u-only", "u-only", "s-only", "s-only"],
        "age": [12, 24] * 3,
        "understood": [10, 90, 20, 95, nan, nan], "spoken": [1, nan, nan, nan, 3, 40],
    })
    # "both" has one spoken count, so its spoken curve would cover a single age.
    marginals = common_bivariate.StudyMarginals(
        ages, zeros, zeros, offsets, offsets, frame, None, np.full_like(zeros, 0.5), np.full_like(zeros, 0.25),
    )
    fig = common_bivariate.plot_study_fans(marginals, 810, output_dir=str(tmp_path), filename="fans")
    common = {"Reference child (average study)", "Administration-weighted child"}
    drawn = [{line.get_label() for line in ax.lines} - common for ax in fig.axes]
    assert drawn == [{"both", "u-only"}, {"s-only"}]
    assert {text.get_text() for text in fig.legends[0].get_texts()} == {"both", "u-only", "s-only"} | common
    saved = pd.read_csv(tmp_path / "fans.csv")
    assert set(saved.loc[saved["understood_median"].notna(), "study"]) == {"both", "u-only"}
    assert set(saved.loc[saved["spoken_median"].notna(), "study"]) == {"s-only"}
