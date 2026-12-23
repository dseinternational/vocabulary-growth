# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Run the signing models' stages after sampling on their real graphs.

Nothing is fitted: prior draws stand in for the posterior. The fits that reach
these stages take hours, so an error in them would otherwise appear only at the
end of a campaign.
"""

import os

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from support import synthetic_graphs

from vocab_growth.models.catalogue import get

pytestmark = [pytest.mark.slow, pytest.mark.xdist_group("signing-predictive")]

DRAWS = 8
CELLS = ["understood_only", "signed_only", "spoken_only", "signed_spoken", "cell_total"]
PRODUCED_CELLS = ["prod_signed_only", "prod_spoken_only", "prod_signed_spoken", "prod_total"]


def mixed_frame(definition, n_rows=synthetic_graphs.N_ROWS):
    """The synthetic frame with each study recording what it does in the real pool.

    The default frame gives every row a cross-tab, which leaves the marginal
    spoken and signed likelihoods with no observations.
    """
    frame = _COMPLETE_FRAME(definition, n_rows)
    frame.loc[frame["study"] != "uk_02", CELLS] = np.nan
    frame.loc[frame["study"] != "nz_01", PRODUCED_CELLS] = np.nan
    frame.loc[frame["study"] == "nz_01", ["understood", "spoken", "signed"]] = np.nan
    return frame


_COMPLETE_FRAME = synthetic_graphs.synthetic_frame


@pytest.fixture(scope="module", params=["vg14", "vg15"])
def finished(request, tmp_path_factory):
    """One signing model's context after its predictive and summary stages."""
    from _pytest.monkeypatch import MonkeyPatch

    patcher = MonkeyPatch()
    try:
        if request.param == "vg15":
            patcher.setattr(synthetic_graphs, "synthetic_frame", mixed_frame)
        context = synthetic_graphs.build_registered_model(
            request.param,
            output_dir=str(tmp_path_factory.mktemp(request.param)),
            monkeypatch=patcher,
        )
    finally:
        patcher.undo()
    with context.model:
        prior = pm.sample_prior_predictive(draws=DRAWS, random_seed=3)
    context.set_trace(
        xr.DataTree.from_dict(
            {
                "posterior": prior["prior"].to_dataset(),
                "constant_data": prior["constant_data"].to_dataset(),
                "observed_data": prior["observed_data"].to_dataset(),
            }
        )
    )
    model = get(request.param)
    stages = dict(model.engine.resolve("stages")(model.definition))
    stages["Posterior predictions"](context)
    stages["Posterior summary"](context)
    return request.param, context


def test_predictions_line_up_with_the_observations_they_check(finished):
    key, context = finished
    predicted = context.trace["posterior_predictive"]
    observed = context.trace["observed_data"]
    names = ["y_u_obs", "y_s_obs", "y_sign_obs"]
    if key == "vg15":
        names += ["cells_obs", "nz_prod_cells_obs"]
    for name in names:
        assert predicted[name].shape == (1, DRAWS, *observed[name].shape), name

    if key == "vg15":
        samples = context.model_samples
        for counts, draws, categories in (
            (samples.cell_obs, samples.cell_pred, 4),
            (samples.prod_cell_obs, samples.prod_cell_pred, 3),
        ):
            assert counts.shape[1] == categories
            # A composition draw divides up its own row's observed total.
            totals = np.broadcast_to(counts.sum(axis=1)[:, None], (len(counts), DRAWS))
            np.testing.assert_array_equal(draws.sum(axis=1), totals)
        assert len(samples.cell_studies) == len(samples.cell_obs)


def test_the_reported_tables_are_written_and_internally_consistent(finished):
    key, context = finished
    directory = context.reporting.output_dir
    assert os.path.isfile(os.path.join(directory, "trace.nc"))

    def table(suffix):
        return pd.read_csv(os.path.join(directory, f"posterior_summary_{suffix}.csv"))

    for suffix in ("u", "s", "sign", "p_any"):
        summary = table(suffix)
        for lower in [c for c in summary if c.endswith("_ci_lo")]:
            name = lower.removesuffix("_ci_lo")
            assert (summary[lower] <= summary[f"{name}_median"]).all(), (suffix, name)
            assert (summary[f"{name}_median"] <= summary[f"{name}_ci_hi"]).all(), (suffix, name)
    if key == "vg15":
        # Only the studies with cross-tabs inform the association.
        assert set(table("psi_study")["study"]) == {"nz_01", "uk_02"}
