# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Run the joint engine's reported tables on a small frame and known draws."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.special import expit

import vocab_growth.models.common_joint_modality as cj
from vocab_growth.models.observation_arrays import recorded_totals

N_TRIALS = 810


@pytest.fixture
def frame():
    """One marginal, one within-understood, one within-produced and one comprehension-only row."""
    return pd.DataFrame({
        "study": ["uk_01", "uk_02", "nz_01", "uk_01"],
        "age": [24.0, 24.0, 24.0, 30.0],
        "understood": [100.0, 90.0, np.nan, 120.0],
        "spoken": [40.0, np.nan, np.nan, np.nan],
        "signed": [30.0, np.nan, np.nan, np.nan],
        "understood_only": [np.nan, 50.0, np.nan, np.nan],
        "signed_only": [np.nan, 10.0, np.nan, np.nan],
        "spoken_only": [np.nan, 25.0, np.nan, np.nan],
        "signed_spoken": [np.nan, 5.0, np.nan, np.nan],
        "cell_total": [np.nan, 90.0, np.nan, np.nan],
        "prod_signed_only": [np.nan, np.nan, 8.0, np.nan],
        "prod_spoken_only": [np.nan, np.nan, 12.0, np.nan],
        "prod_signed_spoken": [np.nan, np.nan, 0.0, np.nan],
        "prod_total": [np.nan, np.nan, 20.0, np.nan],
    })


def test_recorded_totals_read_cross_tab_rows_from_their_cells(frame):
    np.testing.assert_array_equal(recorded_totals(frame, "understood"), frame["understood"])
    np.testing.assert_array_equal(recorded_totals(frame, "spoken"), [40.0, 30.0, 12.0, np.nan])
    np.testing.assert_array_equal(recorded_totals(frame, "signed"), [30.0, 15.0, 8.0, np.nan])


def test_recorded_totals_accept_a_frame_without_cells(frame):
    marginal = frame[["age", "understood", "spoken", "signed"]]
    assert recorded_totals(marginal, "spoken").notna().tolist() == [True, False, False, False]


#: Constant sex coefficients, on the logit scale, for each modelled quantity.
SEX_EFFECTS = {"beta_sex_u": 0.6, "beta_sex_q": -0.4, "beta_sex_sign": 0.2}


@pytest.fixture
def summaries(frame, tmp_path):
    """Write the tables from constant draws, so every expected value is known."""
    n_samples = 40

    def constant(value, ages):
        return np.full((len(ages), n_samples), value)

    query, plot = np.array([24.0, 30.0, 78.0]), np.linspace(20.0, 90.0, 141)
    psi = np.linspace(1.0, 3.0, n_samples)
    samples = SimpleNamespace(
        X_query=query, X_plot=plot, psi=psi, tau_psi=np.linspace(0.1, 0.5, n_samples),
        psi_study=np.vstack([psi, 2 * psi, 3 * psi]),
        psi_study_names=["nz_01", "uk_01", "uk_02"], psi_informed_studies=["nz_01", "uk_02"],
    )
    for grid, ages in (("query", query), ("plot", plot)):
        for name, value in {"p_u": 0.5, "q": 0.4, "r": 0.2, "p_any": 0.5, "p_any_indep": 0.52}.items():
            setattr(samples, f"{name}_{grid}", constant(value, ages))
    context = SimpleNamespace(
        analysis_df=frame,
        model_data=SimpleNamespace(n_trials=N_TRIALS),
        model_samples=samples,
        model_config=SimpleNamespace(
            ages_query=tuple(query), report_max_age_understood=72, report_max_age_signed=60,
        ),
        reporting=SimpleNamespace(ci_prob=0.89, interval_kind="eti", output_dir=str(tmp_path)),
        trace=SimpleNamespace(posterior=xr.Dataset({
            name: (("chain", "draw"), np.full((1, n_samples), value))
            for name, value in SEX_EFFECTS.items()
        })),
        dataframes={},
        plots={},
    )
    cj.posterior_summary(context)
    return tmp_path


def test_monthly_counts_include_cross_tab_administrations(summaries):
    counts = {
        suffix: pd.read_csv(summaries / f"posterior_summary_monthly_{suffix}.csv").set_index("age_months")["n_obs"]
        for suffix in ("u", "s", "sign")
    }
    assert {suffix: int(n.loc[24]) for suffix, n in counts.items()} == {"u": 2, "s": 3, "sign": 3}
    assert {suffix: int(n.loc[30]) for suffix, n in counts.items()} == {"u": 1, "s": 0, "sign": 0}


def test_tables_report_the_population_product_within_each_age_cap(summaries):
    expected = {"u": (0.5, 30), "s": (0.2, 78), "sign": (0.1, 30)}
    for suffix, (probability, last_age) in expected.items():
        table = pd.read_csv(summaries / f"posterior_summary_{suffix}.csv")
        np.testing.assert_allclose(table[f"p_{suffix}_median"], probability)
        np.testing.assert_allclose(table[f"Ey_{suffix}_median"], probability * N_TRIALS)
        assert table["age_months"].max() == last_age


def test_the_association_table_lists_only_studies_with_cells(summaries):
    table = pd.read_csv(summaries / "posterior_summary_psi_study.csv").set_index("study")
    assert table["psi_median"].to_dict() == pytest.approx({"nz_01": 2.0, "uk_02": 6.0})


def test_each_table_reports_its_own_product_up_to_its_own_age_cap(summaries):
    # Comprehension is capped at 72 months and signing at 60. The signed ratio and
    # the total use both, so the tighter cap applies.
    for suffix, column, value, last_age in (
        ("u", "p_u_median", 0.5, 30),
        ("s", "p_s_median", 0.5 * 0.4, 78),
        ("sign", "p_sign_median", 0.5 * 0.2, 30),
        ("q", "q_median", 0.4, 30),
        ("r", "r_median", 0.2, 30),
        ("p_any", "p_any_median", 0.5, 30),
    ):
        table = pd.read_csv(summaries / f"posterior_summary_{suffix}.csv")
        np.testing.assert_allclose(table[column], value)
        assert table["age_months"].max() == last_age, suffix


def test_only_studies_with_cross_tabs_get_an_association_row(summaries):
    table = pd.read_csv(summaries / "posterior_summary_psi_study.csv").set_index("study")
    assert list(table.index) == ["nz_01", "uk_02"]
    np.testing.assert_allclose(table["psi_median"], [2.0, 6.0])


def test_by_sex_tables_shift_each_quantity_by_half_its_coefficient(summaries):
    """Girls and boys sit half a coefficient either side of the pooled logit."""
    pooled = {"beta_sex_u": 0.5, "beta_sex_q": 0.4, "beta_sex_sign": 0.2}
    rates = {
        sex: {
            name: expit(np.log(value / (1 - value)) + half * SEX_EFFECTS[name])
            for name, value in pooled.items()
        }
        for sex, half in (("girls", 0.5), ("boys", -0.5))
    }
    expected = {
        sex: {
            "u": rate["beta_sex_u"],
            "s": rate["beta_sex_u"] * rate["beta_sex_q"],
            "sign": rate["beta_sex_u"] * rate["beta_sex_sign"],
        }
        for sex, rate in rates.items()
    }
    for suffix in ("u", "s", "sign"):
        table = pd.read_csv(summaries / f"posterior_summary_{suffix}_by_sex.csv")
        for sex, rows in table.groupby("sex"):
            np.testing.assert_allclose(rows["Ey_median"], N_TRIALS * expected[sex][suffix])

    difference = pd.read_csv(summaries / "posterior_summary_sex_difference.csv")
    for outcome, suffix in (("understood", "u"), ("spoken", "s"), ("signed", "sign")):
        rows = difference[difference["outcome"] == outcome]
        gap = N_TRIALS * (expected["girls"][suffix] - expected["boys"][suffix])
        np.testing.assert_allclose(rows["Ey_difference_median"], gap)
        assert (rows["P_girls_gt_boys"] == float(gap > 0)).all()
