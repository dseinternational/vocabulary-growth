# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check GP projection, point anchoring and zero-sum study-scale correction.

Projection coefficients use observed rows so reporting grids cannot alter
them. Point anchoring then adds a constant shift, so tests check centred
covariance rather than raw orthogonality. The stabilising ridge permits a
small residual. Zero-sum study effects are rescaled to retain unit marginal
variance.
"""

import numpy as np
import pymc as pm
import pytensor.tensor as pt
import pytest

from vocab_growth.models.gp_utils import _orthogonalise_and_anchor
from vocab_growth.models.study_effects import zero_sum_study_offsets


def _apply(g_np, basis_np, n_obs, anchor_idx):
    """Evaluate ``_orthogonalise_and_anchor`` on numeric inputs."""
    out = _orthogonalise_and_anchor(
        pt.as_tensor_variable(np.asarray(g_np, dtype="float64")),
        pt.as_tensor_variable(np.asarray(basis_np, dtype="float64")),
        n_obs,
        anchor_idx,
    )
    return np.asarray(out.eval())


def _linear_basis(z):
    return np.column_stack([np.ones_like(z), z])


def _grid(n_obs=60, n_plot=80, anchor_z=0.7, seed=0):
    """Observed rows, then plot rows, then a single appended anchor row."""
    rng = np.random.default_rng(seed)
    z_obs = np.linspace(-2.0, 2.0, n_obs)
    z_plot = np.linspace(-3.0, 3.0, n_plot)
    z = np.concatenate([z_obs, z_plot, [anchor_z]])
    anchor_idx = z.size - 1
    return z, n_obs, anchor_idx, rng


def _centered_cov(a, b):
    return float(((a - a.mean()) * (b - b.mean())).mean())


def test_point_anchor_is_exactly_zero():
    z, n_obs, anchor_idx, rng = _grid()
    g = rng.standard_normal(z.size)
    out = _apply(g, _linear_basis(z), n_obs, anchor_idx)
    assert abs(out[anchor_idx]) < 1e-9


def test_orthogonal_to_linear_trend_over_observed_rows():
    z, n_obs, anchor_idx, rng = _grid()
    g = 1.3 + 0.8 * z + rng.standard_normal(z.size)  # deliberate level + slope
    out = _apply(g, _linear_basis(z), n_obs, anchor_idx)
    z_obs, out_obs = z[:n_obs], out[:n_obs]
    # After projecting out [1, z] on the observed rows, the residual has no linear
    # component there (constant-invariant, so unaffected by the anchor shift). The
    # bound is set by the 1e-6 stabilising ridge, not the float epsilon.
    assert abs(_centered_cov(out_obs, z_obs)) < 1e-6


def test_observed_latent_is_invariant_to_the_reporting_grid():
    # Same observed rows and same observed g; different plot rows and plot g.
    z_obs = np.linspace(-2.0, 2.0, 60)
    anchor_z = 0.7
    rng = np.random.default_rng(1)
    g_obs = rng.standard_normal(z_obs.size)
    g_anchor = 0.42  # the anchor row is part of the model — hold it fixed too

    def build(n_plot, plot_seed):
        pr = np.random.default_rng(plot_seed)
        z_plot = np.linspace(-3.0, 3.0, n_plot)
        z = np.concatenate([z_obs, z_plot, [anchor_z]])
        g = np.concatenate([g_obs, pr.standard_normal(n_plot), [g_anchor]])
        out = _apply(g, _linear_basis(z), z_obs.size, z.size - 1)
        return out[: z_obs.size]

    out_a = build(n_plot=80, plot_seed=2)
    out_b = build(n_plot=200, plot_seed=3)
    # Changing only the plot grid (count and values) leaves the observed-row latent
    # unchanged: the projection coefficients come from the observed rows alone.
    assert np.allclose(out_a, out_b, atol=1e-10)


def test_intercept_only_basis_preserves_a_linear_trend():
    # For the free-intercept mean the nuisance basis is [1] only: a linear GP
    # direction is genuine signal and must NOT be projected out.
    z, n_obs, anchor_idx, rng = _grid()
    g = 0.5 + 0.9 * z + 0.1 * rng.standard_normal(z.size)
    out = _apply(g, np.ones((z.size, 1)), n_obs, anchor_idx)
    assert abs(out[anchor_idx]) < 1e-9
    # The slope over the observed rows survives (it was ~0.9, well clear of 0).
    z_obs, out_obs = z[:n_obs], out[:n_obs]
    slope = _centered_cov(out_obs, z_obs) / _centered_cov(z_obs, z_obs)
    assert abs(slope - 0.9) < 0.15


def test_tent_basis_removes_all_three_anchor_directions():
    # The peak ("tent") mean spans three hats, a larger space than [1, z]; after
    # the projection the GP has no component along any column over the observed
    # rows *up to a constant* — the anchor shift restores a shared constant, so
    # the recoverable invariant is centred covariance, not the raw inner product.
    z, n_obs, anchor_idx, rng = _grid(anchor_z=1.0)
    z_low, z_mid, z_hi = -1.0, 0.0, 1.5
    phi_low = np.clip((z_mid - z) / (z_mid - z_low), 0.0, 1.0)
    phi_hi = np.clip((z - z_mid) / (z_hi - z_mid), 0.0, 1.0)
    phi_mid = np.clip(
        np.minimum((z - z_low) / (z_mid - z_low), (z_hi - z) / (z_hi - z_mid)), 0.0, 1.0
    )
    basis = np.column_stack([phi_low, phi_mid, phi_hi])
    g = 2.0 * phi_low - 1.0 * phi_mid + 0.5 * phi_hi + rng.standard_normal(z.size)
    out = _apply(g, basis, n_obs, anchor_idx)
    assert abs(out[anchor_idx]) < 1e-9
    out_obs = out[:n_obs]
    for j in range(basis.shape[1]):
        assert abs(_centered_cov(out_obs, basis[:n_obs, j])) < 1e-6


@pytest.mark.parametrize("centred", [False, True])
@pytest.mark.parametrize("n_studies", [2, 3, 6])
def test_zero_sum_study_offsets_keep_the_requested_scale(n_studies, centred):
    # ZeroSumNormal(sigma=1) has marginal variance (K-1)/K, so the builder must
    # rescale sigma by sqrt(K/(K-1)) for each offset to have variance scale**2.
    scale = 0.5
    with pm.Model(coords={"study_id": range(n_studies)}):
        offsets = zero_sum_study_offsets(
            "delta", scale=scale, n_studies=n_studies, centred=centred
        )
        draws = pm.draw(offsets, draws=40000, random_seed=0)
    assert np.allclose(draws.sum(axis=1), 0.0, atol=1e-6)
    np.testing.assert_allclose(draws.var(axis=0), scale**2, rtol=0.05)
