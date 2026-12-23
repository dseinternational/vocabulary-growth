# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check new-study predictions and offsets against direct simulation.

The posterior is one repeated draw with known curves, so the reference values
come from simulating the stated model here, without the script's own helpers.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.special import expit
from scipy.stats import betabinom

SCRIPT = Path(__file__).parents[1] / "scripts" / "predict_new_study.py"

X_PLOT = np.array([12.0, 72.0])
KAPPA_U, KAPPA_S = 12.0, 8.0
TAU_STUDY_U, TAU_STUDY_Q = 0.4, 0.5
TAU_CHILD_U, TAU_CHILD_Q = 0.9, 1.1


@pytest.fixture(scope="module")
def pns():
    spec = importlib.util.spec_from_file_location("predict_new_study_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _f_u(age):
    return -2.0 + 3.0 * (age - 12.0) / 60.0


def _h(age):
    return -1.5 + 2.0 * (age - 12.0) / 60.0


def _posterior(rho):
    def scalar(value):
        return (("chain", "draw"), [[value]])

    def curve(values):
        return (("chain", "draw", "plot_id"), [[values]])

    return xr.Dataset(
        {
            "f_u_plot": curve(_f_u(X_PLOT)),
            "h_plot": curve(_h(X_PLOT)),
            "kappa_u_plot": curve([KAPPA_U, KAPPA_U]),
            "kappa_s_plot": curve([KAPPA_S, KAPPA_S]),
            "tau_u": scalar(TAU_STUDY_U),
            "tau_q": scalar(TAU_STUDY_Q),
            "tau_subj_u": scalar(TAU_CHILD_U),
            "tau_subj_q": scalar(TAU_CHILD_Q),
            "rho_uq": scalar(rho),
        }
    )


def test_marginal_predictions_match_simulated_children_in_new_studies(pns):
    n_trials, rho = 60, 0.6
    frame = pd.DataFrame(
        {
            "subject_id": ["a", "b", "c"],
            "timepoint": 1,
            "age": [20.0, 40.0, 60.0],
            "understood": [12, 20, 45],
            "spoken": [2, 8, 30],
            # Placed inside the distributions, so `pred_over_form` is a tail
            # probability that can be compared directly.
            "survey_vocab_max": [4, 12, 25],
        }
    )
    result = pns.marginal_prediction(
        _posterior(rho),
        X_PLOT,
        frame,
        np.zeros(40_000, dtype=int),
        np.random.default_rng(1),
        n_trials,
        SimpleNamespace(),
    )

    rng = np.random.default_rng(2)
    size = 1_000_000
    for row in frame.itertuples():
        z_u = rng.standard_normal(size)
        z_q = rho * z_u + np.sqrt(1 - rho**2) * rng.standard_normal(size)
        p = expit(
            _f_u(row.age)
            + TAU_STUDY_U * rng.standard_normal(size)
            + TAU_CHILD_U * z_u
        )
        q = expit(
            _h(row.age) + TAU_STUDY_Q * rng.standard_normal(size) + TAU_CHILD_Q * z_q
        )
        understood = rng.binomial(n_trials, rng.beta(p * KAPPA_U, (1 - p) * KAPPA_U))
        spoken = rng.binomial(understood, rng.beta(q * KAPPA_S, (1 - q) * KAPPA_S))
        expected = {
            "understood": understood,
            "spoken_joint": spoken,
            # Conditioning by keeping only the children who match the count.
            "spoken_given_observed_understood": spoken[understood == row.understood],
        }
        for outcome, sample in expected.items():
            predicted = result[
                (result["outcome"] == outcome) & (result["subject_id"] == row.subject_id)
            ].iloc[0]
            assert predicted["pred_over_form"] == pytest.approx(
                np.mean(sample > row.survey_vocab_max), abs=0.02
            ), (outcome, row.age)
            quantiles = np.percentile(sample, [5.5, 50, 94.5])
            np.testing.assert_allclose(
                predicted[["lo89", "pred_median", "hi89"]].astype(float),
                quantiles,
                atol=1.0,
                err_msg=f"{outcome} at {row.age} months",
            )


def test_the_study_offset_profile_matches_a_simulated_likelihood(pns):
    """One visit per child and no correlation, where the profile is exact."""
    n_trials = 810
    frame = pd.DataFrame(
        {
            "subject_id": range(6),
            "age": [18.0, 24.0, 30.0, 40.0, 50.0, 60.0],
            "understood": [40, 210, 0, 520, 480, 700],
            "spoken": [0, 60, 0, 300, 150, 610],
        }
    )
    result = pns.study_offset(
        _posterior(0.0),
        X_PLOT,
        frame,
        np.zeros(500, dtype=int),
        n_trials,
        SimpleNamespace(),
    ).set_index("quantity")

    z = np.random.default_rng(3).standard_normal(100_000)[:, None]
    spoken_rows = frame[frame["understood"] > 0]
    age, age_s = frame["age"].to_numpy(), spoken_rows["age"].to_numpy()
    cases = {
        "understood": (
            _f_u(age), TAU_CHILD_U, KAPPA_U, frame["understood"].to_numpy(), n_trials
        ),
        "production_ratio": (
            _h(age_s),
            TAU_CHILD_Q,
            KAPPA_S,
            spoken_rows["spoken"].to_numpy(),
            spoken_rows["understood"].to_numpy(),
        ),
    }
    for quantity, (centre, tau, kappa, counts, trials) in cases.items():

        def loglik(offset, centre=centre, tau=tau, kappa=kappa, counts=counts, trials=trials):
            p = expit(centre + offset + tau * z)
            pmf = betabinom.pmf(counts, trials, p * kappa, (1 - p) * kappa)
            return float(np.log(pmf.mean(axis=0)).sum())

        row = result.loc[quantity]
        assert row["n_rows"] == len(counts)
        best = loglik(row["estimated_offset"])
        assert best == pytest.approx(row["max_loglik"], abs=0.05)
        for step in (-0.2, 0.2):
            assert loglik(row["estimated_offset"] + step) < best
        # The interval holds the offsets within 1.92 of the maximum.
        for bound in ("ci95_lo", "ci95_hi"):
            assert best - loglik(row[bound]) == pytest.approx(1.92, abs=0.15)
