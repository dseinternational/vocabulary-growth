# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Drop constant pointwise log-likelihood rows before PSIS-LOO.

A nested count with zero trials has zero log likelihood for every draw.
The helper must keep these rows out of the standard error, count dropped
observations, preserve ordinary scores and leave the input trace unchanged.
"""

import arviz as az
import numpy as np
import pytest
import xarray as xr
from arviz import ELPDData

from vocab_growth.models.common import loo_dropping_degenerate

_NOBS = 25
_VAR = "y_s_obs"


def _synthetic_idata(constant_obs, *, var_name=_VAR, nobs=_NOBS, seed=1):
    """Build an ``InferenceData`` whose ``constant_obs`` log-lik rows are
    exactly constant across draws (the ``n = 0`` degeneracy)."""
    rng = np.random.default_rng(seed)
    chains, draws = 4, 800
    ll = rng.normal(-1.5, 0.5, size=(chains, draws, nobs))
    for i in constant_obs:
        ll[:, :, i] = 0.0
    data = {
        "posterior": {"theta": rng.normal(size=(chains, draws))},
        "log_likelihood": {var_name: ll},
    }
    return az.from_dict(data, dims={var_name: ["obs"]})


def test_bare_loo_gives_constant_observations_no_pareto_k_and_inflates_the_se():
    """Without the drop, ``n = 0`` rows have no Pareto k and distort the SE.

    ArviZ 1.3 raised an error on these rows. ArviZ 1.4 warns and scores them.
    """
    constant = [5, 12]
    idata = _synthetic_idata(constant)
    with pytest.warns(UserWarning, match="Pareto distribution not performed"):
        bare = az.loo(idata, var_name=_VAR, pointwise=True)
    dropped, _ = loo_dropping_degenerate(idata, var_name=_VAR)

    np.testing.assert_array_equal(
        np.flatnonzero(np.isnan(bare.pareto_k)), constant
    )
    # A certain outcome adds zero to the score but not to its variance.
    assert float(bare.elpd) == pytest.approx(float(dropped.elpd))
    assert float(bare.se) > float(dropped.se)


def test_drops_degenerate_and_computes_loo():
    idata = _synthetic_idata([5, 12])
    loo, n_dropped = loo_dropping_degenerate(idata, var_name=_VAR)
    assert n_dropped == 2
    assert isinstance(loo, ELPDData)


def test_no_degenerate_observations_is_a_no_op():
    idata = _synthetic_idata([])
    loo, n_dropped = loo_dropping_degenerate(idata, var_name=_VAR)
    assert n_dropped == 0
    assert isinstance(loo, ELPDData)


def test_original_idata_not_mutated():
    idata = _synthetic_idata([5, 12])
    before = int(idata.log_likelihood.sizes["obs"])
    loo_dropping_degenerate(idata, var_name=_VAR)
    after = int(idata.log_likelihood.sizes["obs"])
    assert before == after == _NOBS


def test_resolves_single_var_when_var_name_is_none():
    """The ``loo_var_names is None`` engine path passes no ``var_name``; the
    helper must resolve the sole log-likelihood array and still drop/compute."""
    idata = _synthetic_idata([5, 12])
    loo, n_dropped = loo_dropping_degenerate(idata)
    assert n_dropped == 2
    assert isinstance(loo, ELPDData)

def test_nonfinite_is_reported_even_among_otherwise_zero_draws():
    idata = _synthetic_idata([2])
    idata.log_likelihood[_VAR].values[0, 0, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        loo_dropping_degenerate(idata, var_name=_VAR)


def test_small_variation_and_nonzero_constant_scores_are_not_removed(monkeypatch):
    idata = _synthetic_idata([0, 1, 2])
    ll = idata.log_likelihood[_VAR].values
    ll[:, :, 1] = -3.0
    ll[:, :, 2] = -2.0 + np.arange(ll.shape[1]) * 1e-11
    def score(trace, *, var_name, reff):
        kept = trace.log_likelihood[var_name].values
        np.testing.assert_array_equal(kept, ll[:, :, 1:])
        return "scored"
    monkeypatch.setattr(az, "loo", score)
    assert loo_dropping_degenerate(idata, var_name=_VAR) == ("scored", 1)


def test_trial_counts_identify_zero_denominator_despite_roundoff():
    idata = _synthetic_idata([0])
    idata.log_likelihood[_VAR].values[0, 0, 0] = 1e-14
    idata["constant_data"] = xr.Dataset({"s_likelihood_n": ("obs", [0] + [20] * (_NOBS - 1))})
    _, n_dropped = loo_dropping_degenerate(idata, var_name=_VAR)
    assert n_dropped == 1
