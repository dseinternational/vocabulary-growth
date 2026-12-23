# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

import os
from types import SimpleNamespace

import numpy as np
import pytest

from vocab_growth import comparison
from vocab_growth import environment as env


# ---- registry resolution ----
def test_registry_resolution():
    # The output root is resolved at call time (an explicit override, then
    # DSE_VOCAB_GROWTH_OUTPUT_DIR, then the repo-local default), so the expected
    # directory is derived from the same resolution rather than assuming the
    # default; the test then holds wherever the fits have been redirected.
    expected = os.path.join(env.models_output_dir(), "VG11-age-spoken-td-re")
    assert os.path.normcase(comparison.model_dir("vg11")) == os.path.normcase(expected)
    assert comparison.model_dir("vg11").replace("\\", "/").endswith(
        "/models/VG11-age-spoken-td-re"
    )
    assert comparison.n_trials("vg11") == 810
    assert comparison.n_trials("vg10") == 810
    assert comparison.population("vg11") == "td"
    assert comparison.population("vg10") == "ds"
    assert comparison.model_label("vg11") == "VG11 (TD)"
    assert comparison.model_label("vg10") == "VG10 (DS)"
    assert comparison.trace_path("vg10").replace("\\", "/").endswith("trace.nc")


# ---- first_crossing (scalar, CSV curves) ----
def test_first_crossing_linear_interpolation():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([0.0, 10.0, 20.0, 30.0])
    assert comparison.first_crossing(x, y, 15.0) == 1.5


def test_first_crossing_never_reached_is_none():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0, 2.0])
    assert comparison.first_crossing(x, y, 99.0) is None


def test_first_crossing_already_above_is_none():
    # Curve already exceeds the threshold at the youngest grid point: the true
    # crossing lies below the observed range, so the milestone is unidentified
    # rather than clamped to x[0].
    x = np.array([5.0, 6.0, 7.0])
    y = np.array([50.0, 60.0, 70.0])
    assert comparison.first_crossing(x, y, 10.0) is None


def test_first_crossing_exactly_at_first_point_returns_first_x():
    # Equals the threshold exactly at the youngest grid point: a genuine crossing.
    x = np.array([5.0, 6.0, 7.0])
    y = np.array([10.0, 60.0, 70.0])
    assert comparison.first_crossing(x, y, 10.0) == 5.0


# ---- per-draw crossing / interpolation ----
def test_first_crossing_age_recovers_shift():
    ages = np.linspace(0.0, 100.0, 1001)
    U = np.stack([ages, ages + 0.5, ages - 0.3])
    S = U - 5.0
    for n in (10.0, 50.0, 90.0):
        da = comparison.first_crossing_age(S, ages, n) - comparison.first_crossing_age(U, ages, n)
        assert np.allclose(da, 5.0, atol=1e-2)


def test_evaluate_at_ages_interp_and_out_of_range():
    ages = np.array([0.0, 10.0, 20.0])
    Y = np.array([[0.0, 100.0, 200.0]])
    assert np.isclose(comparison.evaluate_at_ages(Y, ages, np.array([5.0]))[0], 50.0)
    assert np.isnan(comparison.evaluate_at_ages(Y, ages, np.array([25.0]))[0])


def test_interp_draws_out_of_range_returns_nan():
    ages = np.array([0.0, 10.0, 20.0])
    Y = np.array([[0.0, 100.0, 200.0]])
    out = comparison.interp_draws(ages, Y, np.array([-1.0, 5.0, 21.0]))
    assert np.isnan(out[0, 0])
    assert np.isclose(out[0, 1], 50.0)
    assert np.isnan(out[0, 2])


# ---- HDI / summary ----
def test_hdi_from_samples_uniform_grid():
    x = np.linspace(0.0, 1.0, 1001)
    lo, hi = comparison.hdi_from_samples(x, 0.5)
    assert np.isclose(hi - lo, 0.5, atol=1e-2)
    assert lo >= 0.0 and hi <= 1.0


def test_summarise_per_N_coverage_and_columns():
    samples = np.tile(np.array([1.0, 2.0, 3.0]), (100, 1))
    samples[:50, 1] = np.nan  # half-missing middle column
    df = comparison.summarise_per_N(samples, np.array([10.0, 20.0, 30.0]))
    assert list(df["coverage"]) == [1.0, 0.5, 1.0]
    assert {"median", "ci50_lo", "ci_hi"}.issubset(df.columns)


# ---- analyses ----
def test_compute_latency_shifted_linear():
    ages = np.linspace(0.0, 100.0, 1001)
    U = np.stack([ages, ages + 0.2])
    S = U - 5.0
    da_df, extra_df = comparison.compute_latency(ages, U, S, np.array([10.0, 50.0]))
    assert np.allclose(da_df["median"], 5.0, atol=1e-2)
    assert np.allclose(extra_df["median"], 5.0, atol=1e-2)


def test_compute_q_at_U_constant_ratio():
    ages = np.linspace(0.0, 100.0, 1001)
    U = np.stack([ages * 8.0, ages * 8.0])  # 0..800
    S = 0.3 * U
    q = comparison.compute_q_at_U(ages, U, S, np.array([100.0, 400.0]))
    assert np.allclose(q[~np.isnan(q)], 0.3, atol=1e-6)


def test_comprehension_equivalent_age_uses_first_crossing_for_nonmonotone_reference():
    ages_ds = np.array([0.0, 1.0])
    U_ds = np.array([[0.0, 7.0]])
    S_ds = U_ds.copy()
    ages_td = np.array([0.0, 1.0, 2.0, 3.0])
    # This reference draw first crosses 7 words between ages 0 and 1, then dips.
    # Plain np.interp(target, W, ages) is undefined here because W is not sorted.
    U_td = np.array([[0.0, 10.0, 5.0, 15.0]])
    S_td = U_td.copy()

    out = comparison.comprehension_equivalent_age(
        ages_ds, U_ds, S_ds, ages_td, U_td, S_td, np.array([1.0])
    )

    assert np.isclose(out["cea_U"][0, 0], 0.7)
    assert np.isclose(out["cea_S"][0, 0], 0.7)


def test_milestone_table_is_median_of_crossings():
    # First crossings are 5, 10 and 20. The first draw then falls below 100,
    # so the median count curve first crosses at 20, rather than 10.
    ages = np.array([0.0, 5.0, 10.0, 20.0, 30.0])
    W = np.array([
        [0.0, 100.0, 0.0, 0.0, 0.0],
        [0.0, 50.0, 100.0, 200.0, 300.0],
        [0.0, 25.0, 50.0, 100.0, 150.0],
    ])
    assert comparison.first_crossing(ages, np.median(W, axis=0), 100.0) == 20.0
    tbl = comparison.milestone_table(W, ages, targets=[100], ci_prob=0.89)
    row = tbl.iloc[0]
    assert row["target_words"] == 100
    assert np.isclose(row["age_median"], 10.0)   # median of {5, 10, 20}
    assert row["prop_reaching"] == 1.0
    assert row["age_ci_lo"] <= 10.0 <= row["age_ci_hi"]


def test_milestone_table_flags_unreached_and_below_support():
    ages = np.array([8.0, 12.0, 16.0])
    # Draw 0 never reaches 400 on the grid; draw 1 is already above 400 at the
    # youngest age (crossing below support). Neither has an identified crossing,
    # so neither contributes to the age summary or prop_reaching.
    W = np.array([
        [10.0, 50.0, 120.0],   # never reaches 400
        [500.0, 600.0, 700.0],  # already > 400 at age 8 → unidentified
    ])
    tbl = comparison.milestone_table(W, ages, targets=iter([400]))
    row = tbl.iloc[0]
    assert row["prop_reaching"] == 0.0
    assert row["age_median"] is None


# ---- dq_contrast_facts (matched-comprehension prose derivation) ----
def _dq_frame(rows):
    """Build a summarise_draws-shaped Δq frame from (words, median, lo, hi, cov)."""
    import pandas as pd

    return pd.DataFrame(
        rows,
        columns=["words", "dq_median", "dq_ci_lo", "dq_ci_hi", "dq_coverage"],
    )


def test_dq_contrast_facts_missing_or_empty_is_none():
    import pandas as pd

    assert comparison.dq_contrast_facts(None) is None
    assert comparison.dq_contrast_facts(pd.DataFrame()) is None
    # Present but every point below the coverage floor: conditional summaries are
    # dropped rather than reported, so there is nothing to say.
    thin = _dq_frame([(50, 0.05, 0.01, 0.09, 0.10)])
    assert comparison.dq_contrast_facts(thin) is None


def test_dq_contrast_facts_extents_peak_and_direction():
    # Medians rise through zero; only two intervals exclude zero above it.
    facts = comparison.dq_contrast_facts(_dq_frame([
        (30, -0.014, -0.033, +0.001, 1.0),
        (50, -0.001, -0.018, +0.014, 1.0),
        (100, +0.034, +0.013, +0.051, 1.0),
        (175, +0.063, +0.021, +0.095, 1.0),
        (200, +0.049, -0.019, +0.097, 1.0),
    ]))
    assert facts["covered"] == (30.0, 200.0)
    assert facts["positive"] == (100.0, 175.0)   # interval excludes zero
    assert facts["negative"] is None             # never credibly negative
    assert facts["peak"]["words"] == 175         # largest magnitude
    assert facts["rises"] is True                # advantage grows with vocabulary


def test_dq_contrast_facts_peak_is_signed_not_largest_positive():
    # A contrast that is mostly negative must report the negative peak, not the
    # largest positive point, or the prose would invert the finding.
    facts = comparison.dq_contrast_facts(_dq_frame([
        (30, -0.20, -0.30, -0.10, 1.0),
        (60, -0.05, -0.12, +0.02, 1.0),
        (90, +0.02, -0.04, +0.08, 1.0),
    ]))
    assert facts["peak"]["dq_median"] == -0.20
    assert facts["negative"] == (30.0, 30.0)
    assert facts["positive"] is None
    assert facts["rises"] is True


def test_dq_contrast_facts_applies_coverage_floor():
    facts = comparison.dq_contrast_facts(_dq_frame([
        (25, -0.017, -0.036, -0.001, 0.44),   # below the floor: excluded
        (30, -0.014, -0.033, +0.001, 1.00),
        (100, +0.034, +0.013, +0.051, 1.00),
        (150, +0.059, +0.029, +0.084, 1.00),
    ]))
    assert facts["covered"][0] == 30.0        # not 25
    assert facts["negative"] is None          # the credible-negative point was filtered
    assert len(facts["table"]) == 3


def test_dq_contrast_facts_direction_undefined_for_two_points():
    facts = comparison.dq_contrast_facts(_dq_frame([
        (100, +0.03, +0.01, +0.05, 1.0),
        (150, +0.06, +0.03, +0.08, 1.0),
    ]))
    assert facts["rises"] is None              # no monotone claim from two points
    assert facts["positive"] == (100.0, 150.0)


# ---- between-child heterogeneity (subject random-effect scale) ----
def test_child_spread_single_returns_tau_exactly():
    # One Normal intercept on the outcome's own logit: the SD of the child's logit
    # p *is* tau, at every age and whatever the population trajectory does.
    f = np.array([[-6.0, -2.0, 0.0, 3.0], [-1.0, -1.0, -1.0, -1.0]])
    tau = np.array([0.4, 1.7])
    tau_logit, _ = comparison.child_spread_single(f, tau, 810)
    assert tau_logit.shape == f.shape
    assert np.allclose(tau_logit[0], 0.4)
    assert np.allclose(tau_logit[1], 1.7)


def test_child_spread_single_word_sd_matches_monte_carlo():
    rng = np.random.default_rng(20260808)
    f = np.array([[-4.0, -1.0, 0.5]])
    tau, n = 0.9, 810
    _, sd_words = comparison.child_spread_single(f, np.array([tau]), n)
    z = rng.standard_normal((400_000, 1))
    p = 1.0 / (1.0 + np.exp(-(f + tau * z)))
    assert np.allclose(sd_words[0], n * p.std(axis=0), rtol=0.02)


def test_child_spread_product_matches_monte_carlo():
    # The joint model's induced spoken scale is the quantity with no parameter to
    # read off, so it is the one that has to be checked against brute force. Kept
    # to moderate proportions: out in the lower tail the *Monte Carlo* estimate of
    # a word SD is the noisy one, and the comparison stops testing the quadrature.
    rng = np.random.default_rng(20260808)
    f_u = np.array([[-2.0, 0.0, 1.0]])
    h = np.array([[-1.5, 0.0, 0.5]])
    tau_u, tau_q, n = 0.8, 1.4, 810
    tau_logit, sd_words = comparison.child_spread_product(
        f_u, h, np.array([tau_u]), np.array([tau_q]), n
    )
    z1 = rng.standard_normal((400_000, 1))
    z2 = rng.standard_normal((400_000, 1))
    p = (1.0 / (1.0 + np.exp(-(f_u + tau_u * z1)))) * (
        1.0 / (1.0 + np.exp(-(h + tau_q * z2)))
    )
    logit_p = np.log(p) - np.log1p(-p)
    assert np.allclose(tau_logit[0], logit_p.std(axis=0), rtol=0.02)
    assert np.allclose(sd_words[0], n * p.std(axis=0), rtol=0.02)


def test_child_spread_product_correlated_matches_monte_carlo():
    # Same brute-force check as above, but with the two child deviations drawn
    # from the joint distribution VG20 actually fits. If the Cholesky applied to
    # the quadrature nodes is wrong, this is where it shows: the independent case
    # would still pass every other test in this file.
    rng = np.random.default_rng(20260819)
    f_u = np.array([[-2.0, 0.0, 1.0]])
    h = np.array([[-1.5, 0.0, 0.5]])
    tau_u, tau_q, rho, n = 0.8, 1.4, 0.368, 810
    tau_logit, sd_words = comparison.child_spread_product(
        f_u, h, np.array([tau_u]), np.array([tau_q]), n, rho=np.array([rho])
    )
    z1 = rng.standard_normal((400_000, 1))
    z2 = rho * z1 + np.sqrt(1.0 - rho**2) * rng.standard_normal((400_000, 1))
    p = (1.0 / (1.0 + np.exp(-(f_u + tau_u * z1)))) * (
        1.0 / (1.0 + np.exp(-(h + tau_q * z2)))
    )
    logit_p = np.log(p) - np.log1p(-p)
    assert np.allclose(tau_logit[0], logit_p.std(axis=0), rtol=0.02)
    assert np.allclose(sd_words[0], n * p.std(axis=0), rtol=0.02)


def test_child_spread_product_rho_zero_is_the_independent_case_exactly():
    # `rho=None` must preserve the independent-case result at rho = 0.
    f_u = np.array([[-3.0, -1.0, 0.5], [-2.5, -0.5, 1.0]])
    h = np.array([[-2.0, -0.5, 0.5], [-1.5, 0.0, 0.8]])
    tau_u, tau_q = np.array([0.8, 0.9]), np.array([1.3, 1.2])
    base = comparison.child_spread_product(f_u, h, tau_u, tau_q, 810)
    zero = comparison.child_spread_product(
        f_u, h, tau_u, tau_q, 810, rho=np.zeros(2)
    )
    assert np.array_equal(base[0], zero[0])
    assert np.array_equal(base[1], zero[1])


def test_child_spread_product_positive_rho_widens_and_negative_narrows():
    # Check the direction of the spread change for these selected logits,
    # scales and correlations.
    f_u = np.array([[-3.0, -1.0, 0.5]])
    h = np.array([[-2.0, -0.5, 0.5]])
    tau_u, tau_q = np.array([0.79]), np.array([1.28])
    base_tau, base_sd = comparison.child_spread_product(f_u, h, tau_u, tau_q, 810)
    up_tau, up_sd = comparison.child_spread_product(
        f_u, h, tau_u, tau_q, 810, rho=np.array([0.368])
    )
    down_tau, down_sd = comparison.child_spread_product(
        f_u, h, tau_u, tau_q, 810, rho=np.array([-0.368])
    )
    assert np.all(up_tau > base_tau) and np.all(up_sd > base_sd)
    assert np.all(down_tau < base_tau) and np.all(down_sd < base_sd)


def test_child_spread_product_stays_finite_at_the_correlation_bounds():
    # 1 - rho^2 is clipped at zero rather than trusted: a rho arriving as exactly
    # +/-1 from a summary, or a hair outside it from floating point, must not put
    # a NaN into a published between-child table.
    f_u = np.array([[-3.0, -1.0, 0.5]])
    h = np.array([[-2.0, -0.5, 0.5]])
    tau_u, tau_q = np.array([0.79]), np.array([1.28])
    for rho in (-1.0, 1.0):
        tau_logit, sd_words = comparison.child_spread_product(
            f_u, h, tau_u, tau_q, 810, rho=np.array([rho])
        )
        assert np.all(np.isfinite(tau_logit))
        assert np.all(np.isfinite(sd_words))
        assert np.all(sd_words >= 0.0)


def test_child_spread_product_tau_varies_with_age_at_constant_scales():
    # Both subject scales are constants, yet the induced spoken tau is age-varying
    # because the product passes through two nonlinearities. This is why the joint
    # model has no single spoken subject scale to contrast directly.
    f_u = np.array([[-6.0, -3.0, 0.0]])
    h = np.array([[-5.0, -2.0, 0.5]])
    tau_logit, _ = comparison.child_spread_product(
        f_u, h, np.array([1.0]), np.array([1.0]), 810
    )
    assert tau_logit[0, 0] > tau_logit[0, -1]
    assert not np.allclose(tau_logit[0, 0], tau_logit[0, -1])


def test_child_spread_product_quadrature_has_converged_at_the_default_node_count():
    # Check the default quadrature against more nodes at large selected scales.
    f_u = np.array([[-12.0, -6.0, -2.0]])
    h = np.array([[-10.0, -4.0, -1.0]])
    tau_u, tau_q = np.array([3.0]), np.array([3.0])
    coarse = comparison.child_spread_product(f_u, h, tau_u, tau_q, 810)
    fine = comparison.child_spread_product(f_u, h, tau_u, tau_q, 810, n_nodes=81)
    assert np.allclose(coarse[0], fine[0], rtol=1e-4)     # tau
    assert np.allclose(coarse[1], fine[1], rtol=5e-3)     # sd in words


def test_child_spread_product_is_stable_in_the_far_lower_tail():
    # DS spoken proportions at the young end are small enough that a naive
    # log(p) - log(1-p) on a clipped p would report the clip. Nothing may be
    # non-finite here.
    f_u = np.array([[-30.0, -20.0, -12.0]])
    h = np.array([[-25.0, -18.0, -10.0]])
    tau_logit, sd_words = comparison.child_spread_product(
        f_u, h, np.array([1.5]), np.array([2.0]), 810
    )
    assert np.all(np.isfinite(tau_logit))
    assert np.all(np.isfinite(sd_words))
    assert np.all(sd_words >= 0.0)


# ---------------------------------------------------------------- signing


def _sign_speech_trace(tmp_path, ages, p_u, q, r, pi):
    """A minimal VG15-shaped trace: one chain, two draws, three ages."""
    import xarray as xr

    n_draw = 2
    dims = ("chain", "draw", "plot_id")

    def da(v):
        return xr.DataArray(
            np.broadcast_to(np.asarray(v, dtype=float), (1, n_draw, len(ages))).copy(),
            dims=dims,
        )

    sign_only, both, speak_only = pi
    post = xr.Dataset({
        "p_u_plot": da(p_u), "q_plot": da(q), "r_plot": da(r),
        "p_any_plot": da(np.asarray(sign_only) + np.asarray(both) + np.asarray(speak_only)),
        "p_any_indep_plot": da(np.asarray(sign_only) + np.asarray(both) + np.asarray(speak_only)),
        "pi_sign_only_plot": da(sign_only), "pi_both_plot": da(both),
        "pi_speak_only_plot": da(speak_only),
    })
    # p_any_plot / p_any_indep_plot are unconditional in VG15; scale them here so
    # the fixture matches the engine rather than the cells.
    post["p_any_plot"] = post["p_any_plot"] * da(p_u)
    post["p_any_indep_plot"] = post["p_any_indep_plot"] * da(p_u)
    const = xr.Dataset({"X_plot": xr.DataArray(np.asarray(ages, dtype=float), dims=("plot_id",))})
    path = tmp_path / "trace.nc"
    xr.DataTree.from_dict({"posterior": post, "constant_data": const}).to_netcdf(str(path))
    return str(path)


def test_sign_speech_cells_are_scaled_by_comprehension(tmp_path):
    """Convert cell shares within understood vocabulary to inventory-wide counts.

    Each count is ``n_trials * p_u * pi_cell``. Omitting ``p_u`` inflates it by
    ``1 / p_u``.
    """
    ages = [12.0, 24.0, 36.0]
    p_u = [0.02, 0.10, 0.30]
    cells = ([0.5, 0.4, 0.2], [0.1, 0.2, 0.3], [0.1, 0.2, 0.4])  # sign, both, speak
    path = _sign_speech_trace(tmp_path, ages, p_u, [0.3, 0.4, 0.5], [0.6, 0.6, 0.5], cells)

    got_ages, s = comparison.load_sign_speech_trajectory(path, 810, definition=comparison.MODEL_REGISTRY["vg15"])
    np.testing.assert_allclose(got_ages, ages)
    # sign_only words = p_u * pi_sign_only * n_trials
    np.testing.assert_allclose(s["sign_only"][0], np.array(p_u) * np.array(cells[0]) * 810)
    # and the three cells sum to total expressive vocabulary
    np.testing.assert_allclose(
        s["sign_only"] + s["both"] + s["speak_only"], s["any"], rtol=1e-9
    )


def test_sign_speech_spoken_is_reconstructed_from_p_u_and_q(tmp_path):
    """VG15 emits no p_s_plot — spoken is a ratio of understood in that engine."""
    ages = [12.0, 24.0, 36.0]
    p_u, q = [0.02, 0.10, 0.30], [0.3, 0.4, 0.5]
    path = _sign_speech_trace(
        tmp_path, ages, p_u, q, [0.6, 0.6, 0.5],
        ([0.5, 0.4, 0.2], [0.1, 0.2, 0.3], [0.1, 0.2, 0.4]),
    )
    _, s = comparison.load_sign_speech_trajectory(path, 810, definition=comparison.MODEL_REGISTRY["vg15"])
    np.testing.assert_allclose(s["spoken"][0], np.array(p_u) * np.array(q) * 810)
    np.testing.assert_allclose(s["understood"][0], np.array(p_u) * 810)


def test_sign_speech_r_stays_a_fraction(tmp_path):
    """r is a ratio by construction; a word count of it would be meaningless."""
    r = [0.6, 0.6, 0.5]
    path = _sign_speech_trace(
        tmp_path, [12.0, 24.0, 36.0], [0.02, 0.10, 0.30], [0.3, 0.4, 0.5], r,
        ([0.5, 0.4, 0.2], [0.1, 0.2, 0.3], [0.1, 0.2, 0.4]),
    )
    _, s = comparison.load_sign_speech_trajectory(path, 810, definition=comparison.MODEL_REGISTRY["vg15"])
    np.testing.assert_allclose(s["r"][0], r)
    assert s["r"].max() <= 1.0


# ------------------------------------------- subject-effect correlation


def _subject_effect_trace(tmp_path, u, q):
    """A trace carrying only the two per-child deviation vectors.

    ``u`` and ``q`` are ``(n_draw, n_child)``; one chain keeps the fixture small.
    """
    import xarray as xr

    dims = ("chain", "draw", "subject_id")

    def da(v):
        return xr.DataArray(np.asarray(v, dtype=float)[None, ...], dims=dims)

    post = xr.Dataset({"delta_subj_u": da(u), "delta_subj_q": da(q)})
    path = tmp_path / "trace.nc"
    xr.DataTree.from_dict({"posterior": post}).to_netcdf(str(path))
    return str(path)


def _patch_trace(monkeypatch, path):
    monkeypatch.setattr(comparison, "trace_path", lambda key: path)


def test_subject_effect_correlation_matches_numpy(tmp_path, monkeypatch):
    """The vectorised per-draw correlation is the ordinary one, draw by draw."""
    rng = np.random.default_rng(0)
    u = rng.normal(size=(4, 50))
    q = 0.6 * u + rng.normal(size=(4, 50))
    _patch_trace(monkeypatch, _subject_effect_trace(tmp_path, u, q))

    got, n_children = comparison.subject_effect_correlation("vg10", thin=1)

    assert n_children == 50
    expected = [np.corrcoef(u[i], q[i])[0, 1] for i in range(4)]
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_subject_effect_correlation_recovers_independence(tmp_path, monkeypatch):
    """Independent deviations give a correlation centred on zero, not a bias."""
    rng = np.random.default_rng(1)
    u = rng.normal(size=(200, 400))
    q = rng.normal(size=(200, 400))
    _patch_trace(monkeypatch, _subject_effect_trace(tmp_path, u, q))

    got, _ = comparison.subject_effect_correlation("vg10", thin=1)

    assert abs(float(np.median(got))) < 0.02


def test_subject_effect_correlation_needs_both_vectors(tmp_path, monkeypatch):
    """A trace missing a deviation vector must say so, not return something."""
    import xarray as xr

    post = xr.Dataset({
        "delta_subj_u": xr.DataArray(
            np.zeros((1, 2, 3)), dims=("chain", "draw", "subject_id")
        )
    })
    path = tmp_path / "trace.nc"
    xr.DataTree.from_dict({"posterior": post}).to_netcdf(str(path))
    _patch_trace(monkeypatch, str(path))

    with pytest.raises(ValueError, match="delta_subj_q"):
        comparison.subject_effect_correlation("vg10")


# ============================================================
# VG19: the age-varying child scale
# ============================================================


def test_child_scale_of_age_is_tau0_at_the_reference_age():
    """`tau0` is defined as the spread AT the reference age, so D = 0 must return it."""
    tau0 = np.array([0.9, 1.4, 0.3])
    tau1 = np.array([0.5, 0.2, 0.8])
    rho = np.array([0.43, -0.6, 0.0])
    ages = np.array([24.0, 36.0, 60.0])
    sd = comparison.child_scale_of_age(tau0, tau1, rho, ages, ref_age_months=36.0)
    assert sd.shape == (3, 3)
    np.testing.assert_allclose(sd[:, 1], tau0, rtol=1e-12)


def test_child_scale_of_age_reduces_to_the_constant_model_at_tau1_zero():
    """`tau1 = 0` is the nesting: the model of record's constant offset, at every age."""
    tau0 = np.array([0.9, 1.4])
    ages = np.linspace(8.0, 115.0, 25)
    sd = comparison.child_scale_of_age(
        tau0, np.zeros(2), np.array([0.43, -0.2]), ages, ref_age_months=36.0
    )
    np.testing.assert_allclose(sd, np.broadcast_to(tau0[:, None], sd.shape), rtol=1e-12)


def test_child_scale_of_age_matches_monte_carlo():
    """The closed form is Var(b0 + b1 D); check it against draws from the same block."""
    rng = np.random.default_rng(20260821)
    tau0, tau1, rho = 0.9, 0.35, 0.43
    ages = np.array([12.0, 36.0, 84.0])
    z = rng.standard_normal((400_000, 2))
    b0 = tau0 * z[:, 0]
    b1 = tau1 * (rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1])
    want = np.array([(b0 + b1 * (a - 36.0) / 12.0).std(ddof=0) for a in ages])
    got = comparison.child_scale_of_age(
        np.array([tau0]), np.array([tau1]), np.array([rho]), ages, ref_age_months=36.0
    )[0]
    np.testing.assert_allclose(got, want, rtol=3e-3)


def test_child_spread_single_accepts_an_age_varying_scale():
    """A constant scale passed as (n_draw, n_age) must reproduce the (n_draw,) result."""
    rng = np.random.default_rng(11)
    f = rng.normal(-1.0, 0.5, size=(7, 5))
    tau = np.array([0.8, 1.1, 0.5, 0.9, 1.3, 0.7, 1.0])
    a_logit, a_words = comparison.child_spread_single(f, tau, 810)
    b_logit, b_words = comparison.child_spread_single(
        f, np.broadcast_to(tau[:, None], f.shape).copy(), 810
    )
    np.testing.assert_allclose(a_logit, b_logit, rtol=1e-12)
    np.testing.assert_allclose(a_words, b_words, rtol=1e-12)


def test_child_spread_product_accepts_an_age_varying_scale():
    rng = np.random.default_rng(12)
    f_u = rng.normal(-0.5, 0.4, size=(6, 4))
    h = rng.normal(-1.5, 0.4, size=(6, 4))
    tu = np.array([0.9, 1.0, 0.8, 1.2, 0.7, 1.1])
    tq = np.array([1.2, 1.1, 1.3, 0.9, 1.0, 1.4])
    a = comparison.child_spread_product(f_u, h, tu, tq, 810)
    b = comparison.child_spread_product(
        f_u,
        h,
        np.broadcast_to(tu[:, None], f_u.shape).copy(),
        np.broadcast_to(tq[:, None], h.shape).copy(),
        810,
    )
    for x, y in zip(a, b, strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-12)


def test_child_spread_product_refuses_an_age_varying_scale_with_a_cross_outcome_rho():
    """VG19 and VG20's rho_uq together are a 4x4 this quadrature does not model."""
    f_u = np.zeros((3, 4))
    h = np.zeros((3, 4))
    with pytest.raises(ValueError, match="4x4"):
        comparison.child_spread_product(
            f_u, h, np.ones((3, 4)), np.ones(3), 810, rho=np.full(3, 0.3)
        )


def test_tau_to_draw_age_rejects_a_mismatched_grid():
    f = np.zeros((3, 5))
    with pytest.raises(ValueError, match="expected"):
        comparison.child_spread_single(f, np.ones((3, 4)), 810)


def _slope_trace(tmp_path, ages, f_u, h, tu, tq):
    """A VG19-shaped trace: both outcomes carry (tau0, tau1, rho01), not a scalar."""
    import xarray as xr

    n_draw = f_u.shape[0]

    def grid(v):
        return xr.DataArray(v.reshape(1, n_draw, len(ages)).copy(), dims=("chain", "draw", "plot_id"))

    def scalar(v):
        return xr.DataArray(np.asarray(v, dtype=float).reshape(1, n_draw).copy(), dims=("chain", "draw"))

    post = xr.Dataset({
        "f_u_plot": grid(f_u),
        "h_plot": grid(h),
        "tau_subj_u_0": scalar(tu[0]), "tau_subj_u_1": scalar(tu[1]), "tau_subj_u_rho": scalar(tu[2]),
        "tau_subj_q_0": scalar(tq[0]), "tau_subj_q_1": scalar(tq[1]), "tau_subj_q_rho": scalar(tq[2]),
    })
    const = xr.Dataset({"X_plot": xr.DataArray(np.asarray(ages, dtype=float), dims=("plot_id",))})
    path = tmp_path / "slope_trace.nc"
    xr.DataTree.from_dict({"posterior": post, "constant_data": const}).to_netcdf(str(path))
    return str(path)


def _slope_fixture(tmp_path, monkeypatch):
    ages = np.array([12.0, 24.0, 36.0, 48.0, 60.0])
    rng = np.random.default_rng(21)
    f_u = rng.normal(-1.0, 0.3, size=(4, len(ages)))
    h = rng.normal(-1.5, 0.3, size=(4, len(ages)))
    tu = (np.array([0.8, 0.9, 1.0, 1.1]), np.array([0.20, 0.30, 0.10, 0.25]),
          np.array([0.4, -0.3, 0.0, 0.6]))
    tq = (np.array([1.2, 1.3, 1.1, 1.4]), np.array([0.15, 0.05, 0.30, 0.20]),
          np.array([-0.2, 0.5, 0.3, 0.1]))
    _patch_trace(monkeypatch, _slope_trace(tmp_path, ages, f_u, h, tu, tq))
    return ages, f_u, h, tu, tq


def test_subject_heterogeneity_reads_the_rate_not_just_the_reference_age_spread(
    tmp_path, monkeypatch
):
    """Read the age-varying spread rather than repeating the reference-age scale.

    The slope model also stores ``tau_subj_u = tau0``. Reading only that node
    would discard the slope scale and intercept-slope correlation.
    """
    ages, f_u, _h, tu, _tq = _slope_fixture(tmp_path, monkeypatch)
    _, tau_logit, _, _ = comparison.subject_heterogeneity("vg19", "understood")

    # `child_spread_single` returns the scale itself, so this is exact.
    want = comparison.child_scale_of_age(tu[0], tu[1], tu[2], ages, ref_age_months=36.0)
    np.testing.assert_allclose(tau_logit, want, rtol=1e-12)

    # And it is genuinely age-varying: the flat reading would be wrong everywhere
    # except at the reference age, where the two must agree exactly.
    ref = list(ages).index(36.0)
    np.testing.assert_allclose(tau_logit[:, ref], tu[0], rtol=1e-12)
    assert not np.allclose(tau_logit, tu[0][:, None]), "scale collapsed to tau0"


def test_subject_heterogeneity_slope_scale_follows_the_caller_grid(tmp_path, monkeypatch):
    """Evaluate the child scale at the reported ages.

    The scale is a square root of a quadratic. Interpolating native-grid
    values generally differs from evaluating that function at the target age.
    """
    _ages, _f_u, _h, tu, _tq = _slope_fixture(tmp_path, monkeypatch)
    want_at = np.array([18.0, 30.0, 42.0])
    grid, tau_logit, _, _ = comparison.subject_heterogeneity(
        "vg19", "understood", ages=want_at
    )
    np.testing.assert_allclose(grid, want_at)
    want = comparison.child_scale_of_age(tu[0], tu[1], tu[2], want_at, ref_age_months=36.0)
    np.testing.assert_allclose(tau_logit, want, rtol=1e-12)


def test_subject_heterogeneity_spoken_carries_both_rates(tmp_path, monkeypatch):
    """The induced spoken scale must differ from the constant-offset reading."""
    ages, f_u, h, tu, tq = _slope_fixture(tmp_path, monkeypatch)
    _, tau_logit, sd_words, n = comparison.subject_heterogeneity("vg19", "spoken")

    want, want_sd = comparison.child_spread_product(
        f_u, h,
        comparison.child_scale_of_age(tu[0], tu[1], tu[2], ages, ref_age_months=36.0),
        comparison.child_scale_of_age(tq[0], tq[1], tq[2], ages, ref_age_months=36.0),
        n,
    )
    np.testing.assert_allclose(tau_logit, want, rtol=1e-12)
    np.testing.assert_allclose(sd_words, want_sd, rtol=1e-12)

    flat, _ = comparison.child_spread_product(f_u, h, tu[0], tq[0], n)
    assert not np.allclose(tau_logit, flat), "spoken scale ignored the rates"


def test_product_marginal_kappa_matches_the_graph_form_and_its_limits():
    """The NumPy port must agree with ``likelihood_utils.product_marginal_concentration``.

    That is the form the graph's ``product_marginal`` spoken fallback uses, and
    the DS side of the spoken dispersion contrast now depends on this port
    reproducing it. Also the documented limit: at kappa_U -> inf and p_U = 1 the
    marginal concentration is kappa_S itself.
    """
    import pytensor

    from vocab_growth.models.likelihood_utils import product_marginal_concentration

    p_u = np.array([0.05, 0.30, 0.60, 0.95])
    k_u = np.array([8.0, 40.0, 120.0, 30.0])
    q = np.array([0.10, 0.40, 0.70, 0.99])
    k_s = np.array([5.0, 20.0, 60.0, 15.0])
    graph = product_marginal_concentration(p_u, k_u, q, k_s, epsilon=1e-9)
    want = np.asarray(pytensor.function([], graph)())
    got = comparison.product_marginal_kappa(p_u, k_u, q, k_s)
    assert np.allclose(got, want, rtol=1e-9), (got, want)

    limit = comparison.product_marginal_kappa(
        np.array([1.0]), np.array([1e12]), np.array([0.4]), np.array([20.0])
    )
    assert np.allclose(limit, 20.0, rtol=1e-4), limit


def test_product_marginal_kappa_matches_monte_carlo_moments():
    """kappa_eff is the concentration of the Beta with the product's mean and variance."""
    rng = np.random.default_rng(3)
    p_u, k_u, q, k_s = 0.30, 25.0, 0.45, 12.0
    theta_u = rng.beta(p_u * k_u, (1 - p_u) * k_u, 2_000_000)
    theta_s = rng.beta(q * k_s, (1 - q) * k_s, 2_000_000)
    prod = theta_u * theta_s
    m, v = prod.mean(), prod.var()
    want = m * (1 - m) / v - 1
    got = float(comparison.product_marginal_kappa(p_u, k_u, q, k_s))
    assert abs(got - want) / want < 0.01, (got, want)


def test_load_marginal_spoken_trajectory_rejects_a_univariate_model():
    with pytest.raises(ValueError, match="not a bivariate model"):
        comparison.load_marginal_spoken_trajectory("vg11")


# ----------------------------------------------------------------------------
# The administration-weighted child (#289 task 4.5)
# ----------------------------------------------------------------------------
def _grid_and_scalar(n_draw, ages):
    import xarray as xr

    def grid(v):
        return xr.DataArray(
            np.asarray(v, dtype=float).reshape(1, n_draw, len(ages)).copy(),
            dims=("chain", "draw", "plot_id"),
        )

    def by_study(v):
        v = np.asarray(v, dtype=float)
        return xr.DataArray(v.reshape(1, n_draw, v.shape[-1]).copy(), dims=("chain", "draw", "study_id"))

    const = xr.Dataset({"X_plot": xr.DataArray(np.asarray(ages, dtype=float), dims=("plot_id",))})
    return grid, by_study, const


def _weighted_fixture():
    """Two studies at opposite offsets, each seen at one end of the age range."""
    import pandas as pd

    ages = np.array([12.0, 24.0, 36.0, 48.0, 60.0])
    n_draw = 3
    offsets = np.tile(np.array([[1.0, -1.0]]), (n_draw, 1))  # (draw, study)
    frame = pd.DataFrame({
        "study_code": [0] * 10 + [1] * 10,
        "age": [12.0] * 10 + [60.0] * 10,
        "understood": [60.0] * 10 + [500.0] * 10,
        "spoken": [5.0] * 10 + [300.0] * 10,
    })
    return ages, n_draw, offsets, frame


def test_study_weights_still_normalise_far_from_all_observations():
    _, _, _, frame = _weighted_fixture()
    # At 36 months both studies are 24 months away. Each raw weight rounds to
    # zero with this bandwidth, but the relative weights are exactly equal.
    weights = comparison.administration_weights(frame, np.array([36., 90.]), bandwidth=0.1)
    np.testing.assert_allclose(weights, [[.5, .5], [0., 1.]])
    with pytest.raises(ValueError, match="bandwidth"):
        comparison.administration_weights(frame, np.array([36.]), bandwidth=0.)


def test_univariate_weighted_child_follows_the_studies_present_at_each_age(tmp_path):
    """Weight each study's expected counts by its administrations near each age."""
    import xarray as xr
    from scipy.special import expit

    ages, n_draw, offsets, frame = _weighted_fixture()
    grid, by_study, const = _grid_and_scalar(n_draw, ages)
    post = xr.Dataset({"f_plot": grid(np.zeros((n_draw, len(ages)))), "delta": by_study(offsets)})
    path = tmp_path / "univariate_re.nc"
    xr.DataTree.from_dict({"posterior": post, "constant_data": const}).to_netcdf(str(path))

    got_ages, W = comparison.load_univariate_trajectory_weighted(str(path), 810, frame, bandwidth=3.0, definition=SimpleNamespace(outcome="spoken", ages_query=(60,)))
    np.testing.assert_array_equal(got_ages, ages)
    assert W.shape == (n_draw, len(ages))
    # Only study 0 is sampled at 12 months, only study 1 at 60: the weighted
    # child is that study's child there, not the reference child at f = 0.
    np.testing.assert_allclose(W[:, 0], expit(1.0) * 810, rtol=1e-9)
    np.testing.assert_allclose(W[:, -1], expit(-1.0) * 810, rtol=1e-9)
    # Midway, both studies are equally (and negligibly) near, so the weights
    # normalise to a half each.
    np.testing.assert_allclose(W[:, 2], 0.5 * (expit(1.0) + expit(-1.0)) * 810, rtol=1e-6)

    # A frame that is not the fit's own -- more studies than the posterior
    # carries offsets for -- is refused rather than indexed out of range.
    import pandas as pd

    wrong = pd.DataFrame({"study_code": [0, 1, 2], "age": [12.0, 36.0, 60.0]})
    with pytest.raises(ValueError, match="not the fit's own frame"):
        comparison.load_univariate_trajectory_weighted(str(path), 810, wrong)


def test_joint_weighted_child_matches_the_univariate_construction(tmp_path):
    """Use the same study-weight policy in joint and single-outcome loaders."""
    import xarray as xr
    from scipy.special import expit

    ages, n_draw, offsets, frame = _weighted_fixture()
    grid, by_study, const = _grid_and_scalar(n_draw, ages)
    zeros = np.zeros((n_draw, len(ages)))
    post = xr.Dataset({
        "f_u_plot": grid(zeros), "h_plot": grid(zeros),
        "delta_u": by_study(offsets), "delta_q": by_study(-offsets),
    })
    path = tmp_path / "joint_re.nc"
    xr.DataTree.from_dict({"posterior": post, "constant_data": const}).to_netcdf(str(path))

    got_ages, U, S = comparison.load_population_trajectory_weighted(str(path), 810, frame, bandwidth=3.0, definition=comparison.MODEL_REGISTRY["vg20"])
    np.testing.assert_array_equal(got_ages, ages)
    np.testing.assert_allclose(U[:, 0], expit(1.0) * 810, rtol=1e-9)
    np.testing.assert_allclose(S[:, 0], expit(1.0) * expit(-1.0) * 810, rtol=1e-9)
    np.testing.assert_allclose(U[:, -1], expit(-1.0) * 810, rtol=1e-9)
    np.testing.assert_allclose(S[:, -1], expit(-1.0) * expit(1.0) * 810, rtol=1e-9)

    # Study 1 recorded no spoken count. It has no share of the spoken curve or of
    # the paired curves, but keeps its share of the understood curve.
    comprehension_only = frame.assign(spoken=frame["spoken"].where(frame["study_code"] == 0))
    load = lambda outcome: comparison.load_weighted_outcome_trajectory(  # noqa: E731
        str(path), 810, comprehension_only, outcome, definition=comparison.MODEL_REGISTRY["vg20"])[1]
    np.testing.assert_allclose(load("spoken")[:, -1], expit(1.0) * expit(-1.0) * 810, rtol=1e-9)
    np.testing.assert_allclose(load("understood")[:, -1], expit(-1.0) * 810, rtol=1e-9)
    _, U, _ = comparison.load_population_trajectory_weighted(
        str(path), 810, comprehension_only, definition=comparison.MODEL_REGISTRY["vg20"])
    np.testing.assert_allclose(U[:, -1], expit(1.0) * 810, rtol=1e-9)


# ----------------------------------------------------------------------------
# Total spread (#229 option 4, #289 task 4.12)
# ----------------------------------------------------------------------------
def _simulated_new_children(rng, *, f_u, tau_u, kappa_u, h=None, tau_q=None, kappa_s=None,
                            rho=0.0, n=810, m=400_000):
    """Counts drawn the way the engines' ``y_query`` / ``y_s_query`` draw them.

    A child effect on each logit, a Beta-Binomial understood (or single-outcome)
    count, and for spoken a second Beta-Binomial on the child's own understood
    count. Returns ``(understood, spoken)``, ``spoken`` ``None`` without ``h``.
    """
    z1 = rng.standard_normal(m)
    p_u = 1.0 / (1.0 + np.exp(-(f_u + tau_u * z1)))
    u = rng.binomial(n, rng.beta(p_u * kappa_u, (1 - p_u) * kappa_u))
    if h is None:
        return u, None
    z2 = rho * z1 + np.sqrt(1.0 - rho**2) * rng.standard_normal(m)
    q = 1.0 / (1.0 + np.exp(-(h + tau_q * z2)))
    s = rng.binomial(u, rng.beta(q * kappa_s, (1 - q) * kappa_s))
    return u, s


@pytest.mark.parametrize(
    ("f", "tau", "kappa"),
    [(-1.5, 0.9, 30.0), (-5.5, 1.2, 20.0), (1.0, 0.7, 60.0)],
    ids=["mid", "floor", "upper"],
)
def test_total_spread_single_matches_simulated_new_children(f, tau, kappa):
    """Exact variance, so it must agree with children drawn as the engine draws them."""
    rng = np.random.default_rng(20260914)
    u, _ = _simulated_new_children(rng, f_u=f, tau_u=tau, kappa_u=kappa)
    mean, sd = comparison.total_spread_single(
        np.array([[f]]), np.array([tau]), np.array([[kappa]]), 810
    )
    assert mean[0, 0] == pytest.approx(u.mean(), rel=0.01)
    assert sd[0, 0] == pytest.approx(u.std(), rel=0.01)


@pytest.mark.parametrize(
    ("f_u", "h", "rho"),
    [(-1.0, -0.8, 0.4), (-3.5, -3.0, 0.4), (-1.0, -0.8, 0.0)],
    ids=["mid", "floor", "independent"],
)
def test_total_spread_product_matches_simulated_nested_counts(f_u, h, rho):
    """The nested spoken count, correlation included, needs no marginal approximation."""
    rng = np.random.default_rng(20260915)
    kwargs = dict(f_u=f_u, tau_u=0.9, kappa_u=30.0, h=h, tau_q=1.3, kappa_s=12.0)
    _, s = _simulated_new_children(rng, rho=rho, **kwargs)
    mean, sd = comparison.total_spread_product(
        np.array([[f_u]]), np.array([[h]]), np.array([0.9]), np.array([1.3]),
        np.array([[30.0]]), np.array([[12.0]]), 810,
        rho=None if rho == 0.0 else np.array([rho]),
    )
    assert mean[0, 0] == pytest.approx(s.mean(), rel=0.015)
    assert sd[0, 0] == pytest.approx(s.std(), rel=0.015)


def test_total_spread_without_a_child_effect_is_the_administration_spread():
    """With no child effect only the Beta-Binomial remains, and both forms say so exactly."""
    rng = np.random.default_rng(5)
    f_u = rng.normal(-1.0, 1.0, size=(4, 6))
    h = rng.normal(-1.5, 1.0, size=(4, 6))
    k_u = rng.uniform(5.0, 80.0, size=(4, 6))
    k_s = rng.uniform(5.0, 80.0, size=(4, 6))
    p_u = 1.0 / (1.0 + np.exp(-f_u))
    q = 1.0 / (1.0 + np.exp(-h))

    mean, sd = comparison.total_spread_single(f_u, None, k_u, 810)
    np.testing.assert_allclose(mean, 810 * p_u, rtol=1e-12)
    np.testing.assert_allclose(sd, comparison.implied_sd_y(p_u, k_u, 810), rtol=1e-10)

    # The product's variance is exact, so it equals the Beta-Binomial whose
    # concentration matches the product's two moments -- which is what
    # product_marginal_kappa builds.
    mean_s, sd_s = comparison.total_spread_product(f_u, h, None, None, k_u, k_s, 810)
    np.testing.assert_allclose(mean_s, 810 * p_u * q, rtol=1e-12)
    np.testing.assert_allclose(
        sd_s,
        comparison.implied_sd_y(p_u * q, comparison.product_marginal_kappa(p_u, k_u, q, k_s), 810),
        rtol=1e-8,
    )


def test_total_spread_is_the_child_spread_plus_administration_noise():
    """The child part is child_spread_single's, and the rest is the count's own noise.

    With the Beta degenerate (kappa -> inf) the only noise left is binomial
    sampling of the 810 items, so the variance beyond the child part must be
    ``E_child[n p (1 - p)]`` exactly; a looser Beta only adds to it.
    """
    rng = np.random.default_rng(6)
    f = rng.normal(-1.0, 1.0, size=(3, 5))
    tau = np.array([0.6, 0.9, 1.2])
    _, child = comparison.child_spread_single(f, tau, 810)
    _, loose = comparison.total_spread_single(f, tau, np.full(f.shape, 4.0), 810)
    _, tight = comparison.total_spread_single(f, tau, np.full(f.shape, 1e12), 810)

    x, w = np.polynomial.hermite_e.hermegauss(21)
    w = w / w.sum()
    binomial = sum(
        wi * 810 * p * (1 - p)
        for xi, wi in zip(x, w, strict=True)
        for p in [1.0 / (1.0 + np.exp(-(f + tau[:, None] * xi)))]
    )
    np.testing.assert_allclose(tight**2 - child**2, binomial, rtol=1e-6)
    assert np.all(loose > tight)


def test_total_spread_product_refuses_an_age_varying_scale_with_rho():
    with pytest.raises(ValueError, match="4x4"):
        comparison.total_spread_product(
            np.zeros((2, 3)), np.zeros((2, 3)), np.ones((2, 3)), np.ones(2),
            np.ones((2, 3)), np.ones((2, 3)), 810, rho=np.full(2, 0.2),
        )


def test_total_spread_plan_reads_what_the_child_effect_structure_implies():
    """Which variables are read is decided by the definition's child-effect
    structure: a partitioned scale, a correlation, a child slope, A1's grid, and
    refusals for the factor, the joint engine and the wrong outcome."""
    from dataclasses import replace

    from vocab_growth.models.definitions import MODEL_REGISTRY, AgeVaryingSubjectScale
    from vocab_growth.models.subject_effects import SubjectEffectKind

    plan = comparison.total_spread_plan(MODEL_REGISTRY["vg12"], "understood", "query")
    assert plan.grid_variables == ("p_query", "kappa_query")
    assert plan.scalar_variables == ("tau_subject",)
    assert plan.scale.kind is SubjectEffectKind.VARIANCE_PARTITION

    plan = comparison.total_spread_plan(MODEL_REGISTRY["vg20"], "spoken", "plot")
    assert plan.nested
    assert plan.grid_variables == ("p_u_plot", "kappa_u_plot", "q_plot", "kappa_s_plot")
    assert plan.scalar_variables == ("tau_subj_u", "tau_subj_q", "rho_uq")

    plan = comparison.total_spread_plan(MODEL_REGISTRY["vg21"], "spoken", "plot")
    assert plan.rho_name is None

    plan = comparison.total_spread_plan(MODEL_REGISTRY["vg19"], "understood", "query")
    assert plan.scalar_variables == ("tau_subj_u_0", "tau_subj_u_1", "tau_subj_u_rho")

    a1 = replace(
        MODEL_REGISTRY["vg12"],
        tau_subject_sigma=AgeVaryingSubjectScale(
            anchor_ages=MODEL_REGISTRY["vg12"].kappa.anchor_ages,
            young_sigma=1.5,
            log_ratio_sigma=0.5,
        ),
    )
    plan = comparison.total_spread_plan(a1, "understood", "query")
    assert plan.grid_variables == ("p_query", "kappa_query", "tau_subject_query")
    assert plan.scalar_variables == ()

    with pytest.raises(NotImplementedError, match="factor"):
        comparison.total_spread_plan(MODEL_REGISTRY["vg22"], "spoken", "plot")
    with pytest.raises(ValueError, match="not supported"):
        comparison.total_spread_plan(MODEL_REGISTRY["vg15"], "spoken", "plot")
    with pytest.raises(ValueError, match="cannot serve"):
        comparison.total_spread_plan(MODEL_REGISTRY["vg11"], "understood", "plot")


def _vg20_like_trace(tmp_path, ages, values):
    import xarray as xr

    n_draw = values["p_u_plot"].shape[0]
    post = xr.Dataset({
        name: xr.DataArray(
            np.asarray(v, dtype=float).reshape(1, n_draw, *np.shape(v)[1:]).copy(),
            dims=("chain", "draw", "plot_id")[: 2 + np.ndim(v) - 1],
        )
        for name, v in values.items()
    })
    const = xr.Dataset({"X_plot": xr.DataArray(np.asarray(ages, dtype=float), dims=("plot_id",))})
    path = tmp_path / "vg20_like.nc"
    xr.DataTree.from_dict({"posterior": post, "constant_data": const}).to_netcdf(str(path))
    return str(path)


def test_total_spread_reads_a_trace_through_the_plan(tmp_path, monkeypatch):
    """The registry-keyed reader computes the same thing as the array form, on
    the native grid and on a caller's grid with a draw subset."""
    rng = np.random.default_rng(7)
    ages = np.array([12.0, 24.0, 36.0, 48.0])
    n_draw = 5
    values = {
        "p_u_plot": rng.uniform(0.05, 0.6, size=(n_draw, 4)),
        "q_plot": rng.uniform(0.02, 0.5, size=(n_draw, 4)),
        "kappa_u_plot": rng.uniform(10.0, 60.0, size=(n_draw, 4)),
        "kappa_s_plot": rng.uniform(5.0, 40.0, size=(n_draw, 4)),
        "tau_subj_u": rng.uniform(0.6, 1.0, size=n_draw),
        "tau_subj_q": rng.uniform(0.9, 1.4, size=n_draw),
        "rho_uq": rng.uniform(0.2, 0.5, size=n_draw),
    }
    _patch_trace(monkeypatch, _vg20_like_trace(tmp_path, ages, values))

    def logit(p):
        return np.log(p) - np.log1p(-p)

    got = comparison.total_spread("vg20", "spoken")
    want_mean, want_sd = comparison.total_spread_product(
        logit(values["p_u_plot"]), logit(values["q_plot"]),
        values["tau_subj_u"], values["tau_subj_q"],
        values["kappa_u_plot"], values["kappa_s_plot"], 810, rho=values["rho_uq"],
    )
    np.testing.assert_allclose(got.ages, ages)
    np.testing.assert_allclose(got.sd_words, want_sd, rtol=1e-9)
    np.testing.assert_allclose(got.mean_words, want_mean, rtol=1e-9)
    np.testing.assert_allclose(got.reference_words, 810 * values["p_u_plot"] * values["q_plot"], rtol=1e-12)

    draws = np.array([4, 1])
    at = np.array([18.0, 30.0])
    sub = comparison.total_spread("vg20", "understood", ages=at, draws=draws)
    _, want_sub = comparison.total_spread_single(
        logit(comparison.interp_draws(ages, values["p_u_plot"][draws], at)),
        values["tau_subj_u"][draws],
        comparison.interp_draws(ages, values["kappa_u_plot"][draws], at),
        810,
    )
    np.testing.assert_allclose(sub.ages, at)
    np.testing.assert_allclose(sub.sd_words, want_sub, rtol=1e-9)


def test_value_at_level_reads_each_draw_at_its_own_crossing_age():
    """A curve shifted in age gives the same value at the same level, whatever the shift.

    The shifts put every crossing between grid points, so the interpolation
    inside a grid interval is what is tested, not a lookup at a node.
    """
    ages = np.linspace(8.0, 60.0, 105)
    shifts = np.array([0.13, 6.37, 15.71])
    level_curve = np.clip(10.0 * (ages[None, :] - 8.0 - shifts[:, None]), 0.0, None)
    value = 0.25 * level_curve + 3.0
    levels = np.array([40.0, 200.0])
    crossings = 8.0 + shifts[:, None] + levels[None, :] / 10.0
    on_grid = np.isclose((crossings - 8.0) / 0.5, np.round((crossings - 8.0) / 0.5))
    assert not on_grid.any(), "the test needs crossings between grid points"
    got = comparison.value_at_level(level_curve, value, ages, levels)
    np.testing.assert_allclose(got, [[13.0, 53.0]] * 3, atol=1e-9)


def test_value_at_level_interpolates_a_nonlinear_value_linearly_within_an_interval():
    """Off the grid the value is the linear interpolation of its two neighbours."""
    ages = np.linspace(8.0, 60.0, 105)
    shifts = np.array([0.13, 6.37, 15.71])
    level_curve = np.clip(10.0 * (ages[None, :] - 8.0 - shifts[:, None]), 0.0, None)
    value = np.sin(ages)[None, :] * np.array([[1.0], [2.0], [3.0]])
    got = comparison.value_at_level(level_curve, value, ages, np.array([75.0]))
    crossing = 8.0 + shifts + 7.5
    want = np.array([np.interp(crossing[i], ages, value[i]) for i in range(3)])
    np.testing.assert_allclose(got[:, 0], want, rtol=1e-12)


def test_value_at_level_is_nan_where_a_level_is_not_identified():
    ages = np.array([10.0, 20.0, 30.0])
    curve = np.array([[5.0, 50.0, 80.0], [60.0, 70.0, 90.0]])
    value = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    got = comparison.value_at_level(curve, value, ages, np.array([50.0, 100.0]))
    assert got[0, 0] == pytest.approx(2.0)
    assert np.isnan(got[1, 0]), "already past the level at the youngest age"
    assert np.isnan(got).all(axis=0)[1], "never reached"
