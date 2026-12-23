# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check reporting-age policy against recognised fitted-output tables.

Read ages from columns and from age-labelled probability-table headers.
Several-outcome files need per-series checks. Each check runs on a synthetic
output directory, with and without a table past its cap, and on any fits in the
local output root. Filename mapping limits which artefacts this audit can
classify.
"""

import glob
import os

import numpy as np
import pandas as pd
import pytest

from vocab_growth import environment as env
from vocab_growth.models.definitions import MODEL_REGISTRY
from vocab_growth.reporting_ages import (
    ReportedQuantity,
    max_age_for,
    max_age_for_sign_ratio,
    quantity_for_outcome,
)

# Filename suffix -> the quantity that artefact reports. Order matters: the
# longest suffix must win, or "_sign" is read as "_s".
SUFFIX_QUANTITY = [
    ("_sign", ReportedQuantity.SIGNED),
    ("_u", ReportedQuantity.UNDERSTOOD),
    ("_s", ReportedQuantity.SPOKEN),
    ("_q", ReportedQuantity.RATIO_OF_UNDERSTOOD),
]

# Sign-bearing ratios of understood (r, p_any, the crossover and their derived
# tables): the tighter of the comprehension and signing caps binds, computed by
# max_age_for_sign_ratio. These stems were mapped to SIGNED until #238, which
# encoded the pre-2026-08-22 assumption that the signing cap was always the
# tighter one -- so this test passed while the artefacts ran to 84 beside a
# policy that says 72.
SIGN_RATIO = "sign_ratio"

# Artefacts whose name carries no outcome suffix, mapped explicitly. Anything
# not listed here and not suffixed is skipped rather than guessed at -- a wrong
# guess would make this test assert the wrong policy and read as a pass.
BY_STEM = {
    "production_rate": ReportedQuantity.RATIO_OF_UNDERSTOOD,
    "production_rate_predictive": ReportedQuantity.RATIO_OF_UNDERSTOOD,
    "production_rate_by_understood": ReportedQuantity.RATIO_OF_UNDERSTOOD,
    "comprehension_production_gap": ReportedQuantity.RATIO_OF_UNDERSTOOD,
    "understood_vs_spoken": ReportedQuantity.RATIO_OF_UNDERSTOOD,
    "understood_vs_spoken_predictive": ReportedQuantity.RATIO_OF_UNDERSTOOD,
    "signed_rate": SIGN_RATIO,
    "sign_speech_crossover": SIGN_RATIO,
    "posterior_summary_r": SIGN_RATIO,
    "posterior_summary_p_any": SIGN_RATIO,
    # VG15's sign-ratio artefacts, previously invisible to this test (no
    # outcome suffix, no stem entry).
    "four_cell_composition": SIGN_RATIO,
    "signing_profile": SIGN_RATIO,
    "p_any_identified_vs_bound": SIGN_RATIO,
    "signed_vs_spoken_rate": SIGN_RATIO,
}


def _cap_for(config, quantity):
    """The reporting cap for a stem's quantity, sign-ratio marker included."""
    if quantity == SIGN_RATIO:
        return max_age_for_sign_ratio(config)
    return max_age_for(config, quantity)

# Temporary exemptions for stale outputs, keyed by model ID. The freshness
# check below rejects exemptions once a refit has cleared them.

KNOWN_STALE: dict[str, set[str]] = {}

# Not age-indexed reports: descriptive frames, diagnostics, provenance.
IGNORE_STEMS = {
    "descriptive_statistics",
    "diagnostics",
    "posterior_predictive_calibration",
    "p_any_validation",
    "p_any_validation_gap",
    "joint_trajectory",           # two outcomes; checked separately below
    # Four outcomes with three different caps, so a single-quantity rule cannot
    # describe it. It was mapped to SIGNED until 2026-08-18, which read the file
    # as violating its cap whenever spoken (90) legitimately outran signing (84)
    # -- and, worse, kept VG14's stale-artefact exemption alive after the refit
    # that should have cleared it. Checked by its own test below instead.
    "modality_trajectories",
    "joint_trajectory_intervals",
}


def _quantity_for(stem: str) -> ReportedQuantity | None:
    if stem in IGNORE_STEMS:
        return None
    if stem in BY_STEM:
        return BY_STEM[stem]
    for suffix, quantity in SUFFIX_QUANTITY:
        if stem.endswith(suffix) or f"{suffix}_" in stem:
            return quantity
    return None


def _fitted_dirs():
    """(model_id, output_dir) for every model of record present on disk."""
    out = []
    for model_id, definition in MODEL_REGISTRY.items():
        d = os.path.join(
            env.models_output_dir(), f"{definition.model_id}-{definition.config_name}"
        )
        if os.path.isdir(d) and os.path.isfile(os.path.join(d, "fit_manifest.json")):
            out.append((model_id, d))
    return out


FITTED = _fitted_dirs()
needs_fit = pytest.mark.skipif(not FITTED, reason="no fitted model of record on disk")


def test_the_policy_is_the_one_that_was_agreed():
    """Keep the declared comprehension, signing and spoken cap policy explicit."""

    class _DS:
        ages_query = [12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90]
        report_max_age_understood = 72
        report_max_age_signed = 84

    cfg = _DS()
    assert max_age_for(cfg, ReportedQuantity.UNDERSTOOD) == 72
    assert max_age_for(cfg, ReportedQuantity.RATIO_OF_UNDERSTOOD) == 72
    assert max_age_for(cfg, ReportedQuantity.SIGNED) == 84
    assert max_age_for(cfg, ReportedQuantity.SPOKEN) == 90
    # Sign-bearing ratios (r, p_any): whichever of the two caps is tighter binds.
    assert max_age_for_sign_ratio(cfg) == 72


def test_the_registered_ds_signing_models_carry_the_agreed_caps():
    """The registry's own VG14/VG15 definitions, not a synthetic config."""
    for key in ("vg14", "vg15"):
        definition = MODEL_REGISTRY[key]
        assert max_age_for(definition, ReportedQuantity.UNDERSTOOD) == 72
        assert max_age_for(definition, ReportedQuantity.SIGNED) == 84
        assert max_age_for_sign_ratio(definition) == 72


def test_sign_ratio_takes_the_tighter_cap_in_both_directions():
    """The binding rule must survive either cap moving past the other."""

    class _Cfg:
        ages_query = [12, 90]

        def __init__(self, understood, signed):
            self.report_max_age_understood = understood
            self.report_max_age_signed = signed

    assert max_age_for_sign_ratio(_Cfg(72, 84)) == 72
    assert max_age_for_sign_ratio(_Cfg(84, 72)) == 72
    assert max_age_for_sign_ratio(_Cfg(None, 84)) == 84
    assert max_age_for_sign_ratio(_Cfg(None, None)) is None


def test_spoken_tracks_the_query_grid():
    """The spoken cap is derived, so its coupling to ``ages_query`` is the thing
    to pin -- that coupling is what keeps it fingerprint-backed."""

    class _Cfg:
        ages_query = [12, 24, 36]
        report_max_age_understood = 84

    assert max_age_for(_Cfg(), ReportedQuantity.SPOKEN) == 36


def test_a_model_without_caps_reports_the_whole_grid():
    class _TD:
        ages_query = [9, 12, 15, 18, 21, 24, 27, 30]
        report_max_age_understood = None

    td = _TD()
    assert max_age_for(td, ReportedQuantity.UNDERSTOOD) is None
    assert max_age_for(td, ReportedQuantity.RATIO_OF_UNDERSTOOD) is None
    # Spoken still tracks the grid, which for TD is far below any cap anyway.
    assert max_age_for(td, ReportedQuantity.SPOKEN) == 30


def test_outcome_mapping_rejects_the_unexpected():
    with pytest.raises(ValueError):
        quantity_for_outcome("signed")


def tables_past_their_cap(model_id, output_dir):
    """List tables with an age past their own outcome's reporting cap."""
    config = MODEL_REGISTRY[model_id]
    offenders = []
    for path in sorted(glob.glob(os.path.join(output_dir, "*.csv"))):
        stem = os.path.basename(path)[: -len(".csv")]
        quantity = _quantity_for(stem)
        if quantity is None:
            continue
        cap = _cap_for(config, quantity)
        if cap is None:
            continue
        try:
            table = pd.read_csv(path)
        except Exception:  # noqa: BLE001 - unreadable is a different test's problem
            continue
        age_col = next((c for c in ("age_months", "age") if c in table.columns), None)
        if age_col is None:
            continue
        ages = pd.to_numeric(table[age_col], errors="coerce").dropna()
        if len(ages) and ages.max() > cap + 1e-6:
            if stem in KNOWN_STALE.get(model_id, set()):
                continue
            label = getattr(quantity, "value", quantity)
            offenders.append(f"{stem}: max age {ages.max():g} > {label} cap {cap:g}")
    return offenders


def age_keyed_columns_past_their_cap(model_id, output_dir):
    """List ``pmf``/``cdf`` columns, which carry age in their names (``pmf_84m``)."""
    config = MODEL_REGISTRY[model_id]
    offenders = []
    for path in sorted(glob.glob(os.path.join(output_dir, "*.csv"))):
        stem = os.path.basename(path)[: -len(".csv")]
        if not stem.startswith(("posterior_predictive_pmf", "posterior_predictive_cdf")):
            continue
        quantity = _quantity_for(stem) or quantity_for_outcome(
            MODEL_REGISTRY[model_id].outcome
        )
        cap = _cap_for(config, quantity)
        if cap is None:
            continue
        header = pd.read_csv(path, nrows=0).columns
        for column in header:
            if not column.endswith("m") or "_" not in column:
                continue
            token = column.rsplit("_", 1)[-1][:-1]
            if not token.replace(".", "").isdigit():
                continue
            if float(token) > cap + 1e-6:
                label = getattr(quantity, "value", quantity)
                offenders.append(f"{stem}: column {column} > {label} cap {cap:g}")
    return offenders


def joint_trajectory_problems(model_id, output_dir):
    """Check the two-outcome tables: understood must stop before spoken."""
    config = MODEL_REGISTRY[model_id]
    u_cap = max_age_for(config, ReportedQuantity.UNDERSTOOD)
    s_cap = max_age_for(config, ReportedQuantity.SPOKEN)
    if u_cap is None or s_cap is None:
        return []
    problems = []
    for stem in ("joint_trajectory", "joint_trajectory_intervals"):
        path = os.path.join(output_dir, f"{stem}.csv")
        if not os.path.isfile(path):
            continue
        table = pd.read_csv(path)
        ages = pd.to_numeric(table["age_months"], errors="coerce")
        u = pd.to_numeric(table["understood_median"], errors="coerce")
        s = pd.to_numeric(table["spoken_median"], errors="coerce")
        if ages.max() > s_cap + 1e-6:
            problems.append(f"{stem} runs past the spoken cap")
        if u[ages > u_cap + 1e-6].notna().any():
            problems.append(f"{stem} reports understood past {u_cap:g}")
        if s[ages <= s_cap + 1e-6].isna().all():
            problems.append(f"{stem} has no spoken values inside the spoken cap")
    return problems


def unneeded_exemptions(model_id, output_dir):
    """List stale-artefact exemptions that have outlived the refit that clears them."""
    stale = KNOWN_STALE.get(model_id, set())
    config = MODEL_REGISTRY[model_id]
    unnecessary = []
    for stem in sorted(stale):
        path = os.path.join(output_dir, f"{stem}.csv")
        if not os.path.isfile(path):
            unnecessary.append(f"{stem} (no longer written)")
            continue
        quantity = _quantity_for(stem)
        cap = _cap_for(config, quantity) if quantity else None
        if cap is None:
            continue
        table = pd.read_csv(path)
        age_col = next((c for c in ("age_months", "age") if c in table.columns), None)
        if age_col is None:
            continue
        ages = pd.to_numeric(table[age_col], errors="coerce").dropna()
        if len(ages) and ages.max() <= cap + 1e-6:
            unnecessary.append(f"{stem} (now complies)")
    return unnecessary


def modality_trajectory_problems(model_id, output_dir):
    """Check that each series stops at its own cap on the widest shared age column."""
    path = os.path.join(output_dir, "modality_trajectories.csv")
    if not os.path.isfile(path):
        return []
    config = MODEL_REGISTRY[model_id]
    u_cap = max_age_for(config, ReportedQuantity.UNDERSTOOD)
    s_cap = max_age_for(config, ReportedQuantity.SPOKEN)
    sign_cap = max_age_for(config, ReportedQuantity.SIGNED)
    if None in (u_cap, s_cap, sign_cap):
        return []

    problems = []
    table = pd.read_csv(path)
    ages = pd.to_numeric(table["age_months"], errors="coerce")
    widest = max(u_cap, s_cap, sign_cap)
    if ages.max() > widest + 1e-6:
        problems.append(
            f"modality_trajectories runs to {ages.max():g}, past the widest cap {widest:g}"
        )

    # p_any is a ratio of understood built from the signed ratio: the tighter of
    # the comprehension and signing caps binds (it was min(spoken, signed) until
    # #238, the pre-2026-08-22 components rule).
    any_cap = max_age_for_sign_ratio(config)
    for column, cap in (
        ("understood_median", u_cap),
        ("spoken_median", s_cap),
        ("signed_median", sign_cap),
        ("any_median", any_cap),
    ):
        values = pd.to_numeric(table[column], errors="coerce")
        if values[ages > cap + 1e-6].notna().any():
            problems.append(f"modality_trajectories reports {column} past {cap:g}")
        if values[ages <= cap + 1e-6].isna().all():
            problems.append(f"modality_trajectories has no {column} values inside its cap")
    return problems


CHECKS = (
    tables_past_their_cap,
    age_keyed_columns_past_their_cap,
    joint_trajectory_problems,
    modality_trajectory_problems,
    unneeded_exemptions,
)


@needs_fit
@pytest.mark.parametrize("check", CHECKS)
@pytest.mark.parametrize(("model_id", "output_dir"), FITTED, ids=[m for m, _ in FITTED])
def test_the_fits_on_disk_respect_their_caps(model_id, output_dir, check):
    problems = check(model_id, output_dir)
    assert not problems, f"{model_id}:\n  " + "\n  ".join(problems)


#: The last age VG15 reports in each synthetic table, from its declared caps.
VG15_LAST_AGE = {
    "posterior_summary_u": 72,
    "posterior_summary_s": 90,
    "posterior_summary_sign": 84,
    "posterior_summary_q": 72,
    "signed_rate": 72,
}
#: And in each series of the tables that hold several.
VG15_SERIES = {
    "joint_trajectory": {"understood_median": 72, "spoken_median": 90},
    "modality_trajectories": {
        "understood_median": 72,
        "spoken_median": 90,
        "signed_median": 84,
        "any_median": 72,
    },
}


def _write_vg15_output(directory, *, past=None):
    """Write VG15-shaped tables that respect its caps, except the one named ``past``."""
    grid = np.arange(12, 103, 6)
    for stem, last in VG15_LAST_AGE.items():
        ages = grid[grid <= last + 6 * (stem == past)]
        pd.DataFrame({"age_months": ages, "median": 1.0}).to_csv(
            directory / f"{stem}.csv", index=False
        )
    for stem, last in (("pmf_u", 72), ("cdf_sign", 84)):
        ages = grid[grid <= last + 6 * (stem == past)]
        pd.DataFrame({f"{stem[:3]}_{age}m": [0.5] for age in ages}).to_csv(
            directory / f"posterior_predictive_{stem}.csv", index=False
        )
    for stem, series in VG15_SERIES.items():
        ages = grid[grid <= 90 + 6 * (past == f"{stem}:age_months")]
        table = pd.DataFrame({"age_months": ages})
        for column, last in series.items():
            limit = last + 6 * (past == f"{stem}:{column}")
            table[column] = np.where(ages <= limit, 1.0, np.nan)
        table.to_csv(directory / f"{stem}.csv", index=False)


def _problems(model_id, directory):
    return [problem for check in CHECKS for problem in check(model_id, str(directory))]


def test_an_output_directory_within_its_caps_passes(tmp_path):
    _write_vg15_output(tmp_path)
    assert _problems("vg15", tmp_path) == []


@pytest.mark.parametrize(
    "past",
    [
        *VG15_LAST_AGE,
        "pmf_u",
        "cdf_sign",
        "joint_trajectory:age_months",
        "joint_trajectory:understood_median",
        "modality_trajectories:age_months",
        "modality_trajectories:understood_median",
        "modality_trajectories:signed_median",
        "modality_trajectories:any_median",
    ],
)
def test_one_age_past_a_cap_is_reported(tmp_path, past):
    _write_vg15_output(tmp_path, past=past)
    (problem,) = _problems("vg15", tmp_path)
    assert past.partition(":")[0] in problem


def test_a_single_outcome_table_takes_its_models_outcome(tmp_path):
    """VG12's probability table names no outcome and is capped at 25 months."""
    path = tmp_path / "posterior_predictive_pmf.csv"
    pd.DataFrame({"pmf_24m": [0.5]}).to_csv(path, index=False)
    assert _problems("vg12", tmp_path) == []
    pd.DataFrame({"pmf_24m": [0.5], "pmf_27m": [0.5]}).to_csv(path, index=False)
    assert len(_problems("vg12", tmp_path)) == 1


def test_an_exemption_covers_a_stale_table_only_until_it_complies(tmp_path, monkeypatch):
    monkeypatch.setitem(KNOWN_STALE, "vg15", {"signed_rate"})
    _write_vg15_output(tmp_path, past="signed_rate")
    assert _problems("vg15", tmp_path) == []
    _write_vg15_output(tmp_path)
    assert _problems("vg15", tmp_path) == ["signed_rate (now complies)"]
