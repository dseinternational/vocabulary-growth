# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Combine likelihood factors into one score per administration.

Outcome-level scores and administration-level scores answer different
prediction questions. For a paired row, the spoken likelihood conditions on
the observed understood count. Holding out one outcome term therefore does
not hold out the whole administration.

The combined score sums all factors for each frame row. Stored masks must map
likelihood rows, rather than all recorded rows, back to those administrations.
Synthetic traces make the expected sums explicit.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from vocab_growth.administration_loo import (
    ADMINISTRATION_DIM,
    ADMINISTRATION_VAR,
    LikelihoodFactor,
    administration_log_likelihood,
    attach_administration_log_likelihood,
)

_BIVARIATE = (
    LikelihoodFactor("y_u_obs", "obs_u_mask"),
    LikelihoodFactor("y_s_obs", "obs_s_mask"),
)


class _Trace:
    """The two groups the combination reads, and nothing else."""

    def __init__(self, log_likelihood=None, constant_data=None):
        self.log_likelihood = log_likelihood
        self.constant_data = constant_data


def _factor(values, dim):
    """A pointwise log-likelihood shaped (chain, draw, row[, cell])."""
    array = np.asarray(values, dtype=float)
    dims = ("chain", "draw", dim) + tuple(
        f"{dim}_cell{i}" for i in range(array.ndim - 3)
    )
    return xr.DataArray(
        array,
        dims=dims,
        coords={"chain": np.arange(array.shape[0]), "draw": np.arange(array.shape[1])},
    )


def _trace(masks: dict[str, np.ndarray], factors: dict[str, xr.DataArray]) -> _Trace:
    return _Trace(
        log_likelihood=xr.Dataset(factors),
        constant_data=xr.Dataset(
            {name: ("obs_id", np.asarray(mask)) for name, mask in masks.items()}
        ),
    )


# --- the arithmetic -------------------------------------------------------------


def test_a_paired_administration_becomes_one_case_not_two():
    # Four administrations: rows 0 and 2 paired, row 1 understood-only, row 3
    # spoken-only.
    u_mask = np.array([True, True, True, False])
    s_mask = np.array([True, False, True, True])
    # One chain, one draw, values chosen so every sum is distinguishable.
    u = _factor([[[-1.0, -2.0, -4.0]]], "obs_u_id")   # rows 0, 1, 2
    s = _factor([[[-0.5, -8.0, -16.0]]], "obs_s_id")  # rows 0, 2, 3

    combined = administration_log_likelihood(
        _trace({"obs_u_mask": u_mask, "obs_s_mask": s_mask},
               {"y_u_obs": u, "y_s_obs": s}),
        _BIVARIATE,
    )
    assert combined.dims == ("chain", "draw", ADMINISTRATION_DIM)
    # One entry per administration, not one per likelihood term.
    assert combined.sizes[ADMINISTRATION_DIM] == 4
    assert u.sizes["obs_u_id"] + s.sizes["obs_s_id"] == 6
    np.testing.assert_allclose(
        combined.values[0, 0],
        [
            -1.0 + -0.5,   # paired: both factors summed
            -2.0,          # understood only
            -4.0 + -8.0,   # paired
            -16.0,         # spoken only
        ],
    )


def test_the_kept_rows_are_labelled_by_their_frame_position():
    """A reader must be able to map a held-out case back to its administration."""
    u_mask = np.array([False, True, False, True, False])
    s_mask = np.array([False, False, True, True, False])
    combined = administration_log_likelihood(
        _trace(
            {"obs_u_mask": u_mask, "obs_s_mask": s_mask},
            {
                "y_u_obs": _factor([[[-1.0, -2.0]]], "obs_u_id"),
                "y_s_obs": _factor([[[-3.0, -4.0]]], "obs_s_id"),
            },
        ),
        _BIVARIATE,
    )
    # Row 0 and row 4 carry no factor at all and are absent, not zero.
    np.testing.assert_array_equal(combined[ADMINISTRATION_DIM].values, [1, 2, 3])
    np.testing.assert_allclose(combined.values[0, 0], [-1.0, -3.0, -2.0 + -4.0])


def test_a_composition_factor_contributes_its_row_not_its_cells():
    """VG15's cross-tabulation is stored per row AND per cell.

    The held-out unit is the administration, so a row's cells sum into one
    contribution. Treating each cell as a case would multiply that row's weight
    by four.
    """
    u_mask = np.array([True, True])
    cells_mask = np.array([True, False])
    cells = _factor([[[[-1.0, -2.0, -3.0, -4.0]]]], "obs_cells_id")
    combined = administration_log_likelihood(
        _trace(
            {"obs_u_mask": u_mask, "obs_cells_mask": cells_mask},
            {"y_u_obs": _factor([[[-10.0, -20.0]]], "obs_u_id"), "cells_obs": cells},
        ),
        (
            LikelihoodFactor("y_u_obs", "obs_u_mask"),
            LikelihoodFactor("cells_obs", "obs_cells_mask"),
        ),
    )
    np.testing.assert_allclose(
        combined.values[0, 0], [-10.0 + (-1.0 - 2.0 - 3.0 - 4.0), -20.0]
    )


def test_every_chain_and_draw_is_combined_independently():
    u_mask = np.array([True])
    s_mask = np.array([True])
    u = _factor([[[-1.0], [-2.0]], [[-3.0], [-4.0]]], "obs_u_id")
    s = _factor([[[-0.1], [-0.2]], [[-0.3], [-0.4]]], "obs_s_id")
    combined = administration_log_likelihood(
        _trace({"obs_u_mask": u_mask, "obs_s_mask": s_mask},
               {"y_u_obs": u, "y_s_obs": s}),
        _BIVARIATE,
    )
    np.testing.assert_allclose(
        combined.values[..., 0], [[-1.1, -2.2], [-3.3, -4.4]]
    )


# --- what it refuses ------------------------------------------------------------


def test_a_mask_that_does_not_match_its_factor_raises():
    """Reject a mask whose selected rows do not match the likelihood length."""
    u_mask = np.array([True, True, True])
    s_mask = np.array([True, True, True])  # claims 3 rows
    with pytest.raises(ValueError, match="finding 3"):
        administration_log_likelihood(
            _trace(
                {"obs_u_mask": u_mask, "obs_s_mask": s_mask},
                {
                    "y_u_obs": _factor([[[-1.0, -2.0, -3.0]]], "obs_u_id"),
                    "y_s_obs": _factor([[[-1.0, -2.0]]], "obs_s_id"),  # stores 2
                },
            ),
            _BIVARIATE,
        )


@pytest.mark.parametrize("missing", ["y_s_obs", "obs_s_mask"])
def test_a_missing_factor_or_mask_yields_nothing_rather_than_a_partial_score(missing):
    """Do not report an administration score with a missing declared factor."""
    masks = {"obs_u_mask": np.array([True]), "obs_s_mask": np.array([True])}
    factors = {
        "y_u_obs": _factor([[[-1.0]]], "obs_u_id"),
        "y_s_obs": _factor([[[-2.0]]], "obs_s_id"),
    }
    masks.pop(missing, None)
    factors.pop(missing, None)
    assert administration_log_likelihood(_trace(masks, factors), _BIVARIATE) is None


def test_a_term_the_model_does_not_have_is_skipped():
    """The joint engine adds the produced-cell term only when nz_01 has rows."""
    combined = administration_log_likelihood(
        _trace(
            {"obs_u_mask": np.array([True, True]), "obs_s_mask": np.array([False, False])},
            {"y_u_obs": _factor([[[-1.0, -2.0]]], "obs_u_id")},
        ),
        _BIVARIATE,
    )
    np.testing.assert_allclose(combined.values[0, 0], [-1.0, -2.0])


def test_a_trace_without_the_groups_yields_nothing():
    assert administration_log_likelihood(_Trace(), _BIVARIATE) is None


def test_no_observed_rows_yields_nothing():
    combined = administration_log_likelihood(
        _trace(
            {"obs_u_mask": np.array([False, False]), "obs_s_mask": np.array([False, False])},
            {
                "y_u_obs": _factor(np.zeros((1, 1, 0)), "obs_u_id"),
                "y_s_obs": _factor(np.zeros((1, 1, 0)), "obs_s_id"),
            },
        ),
        _BIVARIATE,
    )
    assert combined is None


# --- attaching it ---------------------------------------------------------------


def test_attaching_adds_the_variable_and_is_idempotent():
    trace = _trace(
        {"obs_u_mask": np.array([True, True]), "obs_s_mask": np.array([True, False])},
        {
            "y_u_obs": _factor([[[-1.0, -2.0]]], "obs_u_id"),
            "y_s_obs": _factor([[[-3.0]]], "obs_s_id"),
        },
    )
    assert attach_administration_log_likelihood(trace, _BIVARIATE)
    assert ADMINISTRATION_VAR in trace.log_likelihood.data_vars
    stored = trace.log_likelihood[ADMINISTRATION_VAR].values.copy()

    # Re-running diagnostics must not recompute or double it.
    assert attach_administration_log_likelihood(trace, _BIVARIATE)
    np.testing.assert_array_equal(
        trace.log_likelihood[ADMINISTRATION_VAR].values, stored
    )
    np.testing.assert_allclose(stored[0, 0], [-1.0 + -3.0, -2.0])


def test_attaching_reports_failure_rather_than_raising():
    """A trace written before this existed must not break a re-run."""
    assert not attach_administration_log_likelihood(_Trace(), _BIVARIATE)


# --- what the engines declare ---------------------------------------------------


def test_every_multi_outcome_engine_declares_its_factors(monkeypatch):
    """Capture the factors the engines actually pass to the shared scorer."""
    from types import SimpleNamespace

    from vocab_growth.models import (
        common_bivariate,
        common_joint_modality,
        common_trivariate,
    )
    from vocab_growth.models.definitions import MODEL_REGISTRY

    context = SimpleNamespace(trace=SimpleNamespace(posterior=xr.Dataset()))
    for module, key, expected in (
        (common_bivariate, "vg10", {"y_u_obs", "y_s_obs"}),
        (common_trivariate, "vg14", {"y_u_obs", "y_s_obs", "y_sign_obs"}),
        (common_joint_modality, "vg15", {"y_u_obs", "y_s_obs", "y_sign_obs", "cells_obs", "nz_prod_cells_obs"}),
    ):
        captured = {}
        monkeypatch.setattr(module, "_shared_diagnostics", lambda ctx, dest=captured, **kwargs: dest.update(kwargs))
        if module is common_trivariate:
            module.diagnostics(context)
        else:
            module.diagnostics(context, MODEL_REGISTRY[key])
        assert {f.variable for f in captured["administration_factors"]} == expected


def test_the_single_outcome_engine_needs_no_combination():
    """A single outcome already has one likelihood term per administration."""
    import inspect

    from vocab_growth.models import common

    source = inspect.getsource(common.fit_single_outcome_model)
    assert "administration_factors" not in source


def test_the_total_log_likelihood_is_conserved():
    """Regrouping factors must preserve total log likelihood for every draw."""
    rng = np.random.default_rng(3)
    n = 12
    u_mask = rng.random(n) < 0.8
    s_mask = rng.random(n) < 0.6
    u_mask[0] = s_mask[0] = True  # at least one paired row
    u = _factor(rng.normal(size=(2, 5, int(u_mask.sum()))), "obs_u_id")
    s = _factor(rng.normal(size=(2, 5, int(s_mask.sum()))), "obs_s_id")

    combined = administration_log_likelihood(
        _trace({"obs_u_mask": u_mask, "obs_s_mask": s_mask},
               {"y_u_obs": u, "y_s_obs": s}),
        _BIVARIATE,
    )
    per_term = u.sum(dim="obs_u_id") + s.sum(dim="obs_s_id")
    per_case = combined.sum(dim=ADMINISTRATION_DIM)
    np.testing.assert_allclose(per_case.values, per_term.values, rtol=0, atol=1e-12)


def test_an_impossible_observation_survives_but_a_missing_one_does_not():
    """Preserve zero-probability observations and reject undefined scores.

    A log likelihood of ``-inf`` records zero probability under the model.
    ``NaN`` is undefined and must raise rather than enter a reported score.
    """
    masks = {"obs_u_mask": np.array([True, True]), "obs_s_mask": np.array([True, True])}

    combined = administration_log_likelihood(
        _trace(
            masks,
            {
                "y_u_obs": _factor([[[-np.inf, -2.0]]], "obs_u_id"),
                "y_s_obs": _factor([[[-0.5, -4.0]]], "obs_s_id"),
            },
        ),
        _BIVARIATE,
    )
    np.testing.assert_array_equal(combined.values[0, 0], [-np.inf, -6.0])

    with pytest.raises(ValueError, match="NaN"):
        administration_log_likelihood(
            _trace(
                masks,
                {
                    "y_u_obs": _factor([[[np.nan, -2.0]]], "obs_u_id"),
                    "y_s_obs": _factor([[[-0.5, -4.0]]], "obs_s_id"),
                },
            ),
            _BIVARIATE,
        )


def test_one_array_declared_as_two_factors_is_refused():
    """Reject duplicate trace variables to prevent double counting."""
    masks = {"obs_u_mask": np.array([True, True]), "obs_s_mask": np.array([True, True])}
    factors = {"y_u_obs": _factor([[[-1.0, -2.0]]], "obs_u_id")}
    with pytest.raises(ValueError, match="more than once"):
        administration_log_likelihood(
            _trace(masks, factors),
            (LikelihoodFactor("y_u_obs", "obs_u_mask"), LikelihoodFactor("y_u_obs", "obs_s_mask")),
        )
