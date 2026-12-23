# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for declarative model specification validation."""

import importlib
from dataclasses import replace

import pytest

from vocab_growth.models.catalogue import CATALOGUE
from vocab_growth.models.cross_lag import validate_cross_lag
from vocab_growth.models.definitions import (
    MODEL_REGISTRY,
    VG01,
    VG16,
    AgeVaryingSubjectScale,
    KappaAnchorPriorParams,
    KappaPriorParams,
    _kappa_priors,
    validate_model_definition,
    validate_model_registry,
)
from vocab_growth.models.likelihood_utils import LAG_BASELINES, LAG_ZERO_TREATMENTS


def test_all_registered_model_definitions_are_valid():
    assert MODEL_REGISTRY
    validate_model_registry()


@pytest.mark.parametrize("definition", MODEL_REGISTRY.values(), ids=MODEL_REGISTRY)
def test_each_registered_model_definition_validates(definition):
    validate_model_definition(definition)


def test_definition_rejects_unsorted_query_ages():
    invalid = replace(VG01, ages_query=[24, 12])

    with pytest.raises(ValueError, match="sorted"):
        validate_model_definition(invalid)


@pytest.mark.parametrize("config_name", ["../escape", "nested/path", r"nested\path", ".."])
def test_definition_rejects_unsafe_output_path_label(config_name):
    invalid = replace(VG01, config_name=config_name)

    with pytest.raises(ValueError, match="path-safe"):
        validate_model_definition(invalid)


def test_definition_rejects_reference_age_outside_explicit_gp_domain():
    invalid = replace(VG01, gp_domain_months=(20, 80))

    with pytest.raises(ValueError, match="must lie in its GP domain"):
        validate_model_definition(invalid)


def test_cross_lag_requires_understood_subject_effect():
    invalid = replace(VG16, use_subject_re_u=False)

    with pytest.raises(ValueError, match="requires use_subject_re_u"):
        validate_model_definition(invalid)


def test_definition_rejects_unknown_lag_baseline():
    invalid = replace(VG16, lag_baseline="between")

    with pytest.raises(ValueError, match="lag_baseline"):
        validate_model_definition(invalid)


def test_definition_rejects_unknown_lag_zero_handling():
    """Reject an unknown lag policy before data preparation or graph construction."""
    invalid = replace(VG16, lag_zero_handling="jeffreys")

    with pytest.raises(ValueError, match="lag_zero_handling"):
        validate_model_definition(invalid)


@pytest.mark.parametrize("key, changes, message", [
    ("vg20", {"spoken_fallback": "paired"}, "Unknown spoken_fallback"),
    ("vg20", {"clamp_mean_above_hi_anchor": "q-only"}, "Unknown mean clamp"),
    ("vg16", {"lag_max_gap_months": -3.0}, "lag_max_gap_months must be positive"),
    ("vg15", {"report_max_age_signed": 5}, "report_max_age_signed would report no query age"),
    ("vg10", {"tau_subj_u_sigma": AgeVaryingSubjectScale((36.0, 36.0), 1.5, 0.5)}, "tau_subj_u_sigma.anchor_ages"),
    ("vg10", {"tau_subj_u_sigma": AgeVaryingSubjectScale((72.0, 18.0), 1.5, 0.5)}, "tau_subj_u_sigma.anchor_ages"),
])
def test_definition_rejects_values_that_would_fail_or_mean_nothing_later(key, changes, message):
    with pytest.raises(ValueError, match=message):
        validate_model_definition(replace(MODEL_REGISTRY[key], **changes))


@pytest.mark.parametrize("key, changes", [
    ("vg01", {"min_study_observations": 200}),
    ("vg01", {"one_observation_per_subject": True}),
    ("vg01", {"use_subject_re": True}),
    ("vg01", {"anchor_g_at_ref": True}),
    ("vg05", {"exclude_studies": ("us_01",)}),
    ("vg05", {"dse_native_only": True}),
    ("vg05", {"max_age_months": 48}),
    ("vg05", {"min_study_observations": 200}),
    ("vg05", {"one_observation_per_subject": True}),
    ("vg05", {"use_subject_re_u": True}),
    ("vg05", {"use_cross_lag": True}),
    ("vg05", {"anchor_g_q_at_ref": True}),
    ("vg05", {"sex_effect_sigma": 0.5}),
])
def test_plain_engines_refuse_options_they_do_not_implement(key, changes):
    """The refusal must come before the data are read, not from a missing database."""
    engine = CATALOGUE[key].engine
    definition = replace(MODEL_REGISTRY[key], **changes)
    message = f"{next(iter(changes))}.* engine does not implement"
    with pytest.raises(ValueError, match=message):
        engine.resolve("frame_builder")(definition)
    with pytest.raises(ValueError, match=message):
        importlib.import_module(engine.module).build_model_graph(None, definition)


@pytest.mark.parametrize("baseline", LAG_BASELINES)
def test_definition_accepts_every_declared_lag_baseline(baseline):
    """`LAG_BASELINES` is the engine's tuple too, so this pins both checks at once."""
    validate_model_definition(replace(VG16, lag_baseline=baseline))
    validate_cross_lag(baseline, subject_re_u_active=True)


@pytest.mark.parametrize("treatment", LAG_ZERO_TREATMENTS)
def test_definition_accepts_every_declared_lag_zero_treatment(treatment):
    validate_model_definition(replace(VG16, lag_zero_handling=treatment))


def test_definition_rejects_unordered_kappa_anchors():
    invalid = replace(VG01, kappa=replace(VG01.kappa, anchor_ages=(36.0, 18.0)))

    with pytest.raises(ValueError, match=r"kappa\.anchor_ages must be ordered"):
        validate_model_definition(invalid)


def test_definition_rejects_kappa_anchor_outside_the_gp_domain():
    # The anchors are reference ages like slope_anchors, so they are held to the
    # same rule: a prior stated at an age the model never sees is not checkable.
    invalid = replace(VG01, kappa=replace(VG01.kappa, anchor_ages=(4.0, 36.0)))

    with pytest.raises(ValueError, match="must lie in its GP domain"):
        validate_model_definition(invalid)


# Check each outcome's declared dispersion prior separately. Calibration depends
# on its outcome and grouping structure; a shared frame alone is insufficient.
# The signed ratio keeps the legacy form where no two-anchor calibration exists.

_ANCHORED_OUTCOMES = {
    "vg01": {"kappa"},
    "vg02": {"kappa"},
    "vg03": {"kappa"},
    "vg04": {"kappa"},
    "vg09": {"kappa_u", "kappa_s"},
    "vg10": {"kappa_u", "kappa_s"},
    "vg11": {"kappa"},
    "vg12": {"kappa"},
    "vg13": {"kappa_u", "kappa_s"},
    "vg14": {"kappa_u", "kappa_s"},
    "vg15": {"kappa_u", "kappa_s"},
    "vg16": {"kappa_u", "kappa_s"},
    # VG19 and VG20 both derive from VG10, so both inherit the two-anchor form.
    "vg19": {"kappa_u", "kappa_s"},
    "vg20": {"kappa_u", "kappa_s"},
    # VG21 derives from VG13 and VG22 from VG10, so both inherit the
    # two-anchor form. VG21 moves its anchor AGES to (12, 20) to sit inside
    # the wider window; the form is unchanged.
    "vg21": {"kappa_u", "kappa_s"},
    "vg22": {"kappa_u", "kappa_s"},
    # VG23 derives from VG13 and shares its nested prior blocks outright
    # (_as_definition_subclass is shallow), so its anchor ages are VG13's
    # (12, 17) rather than VG21's.
    "vg23": {"kappa_u", "kappa_s"},
    # VG24 derives from VG15 and shares its nested prior blocks outright, so it
    # carries the same two-anchor form on both outcomes (#296). VG25 derives from
    # VG24 and inherits the same pair again (#297).
    "vg24": {"kappa_u", "kappa_s"},
    "vg25": {"kappa_u", "kappa_s"},
    # VG26 derives from VG21 and shares its nested prior blocks outright, so its
    # anchor ages are VG21's (12, 20) rather than VG13's.
    "vg26": {"kappa_u", "kappa_s"},
}


@pytest.mark.parametrize("model_id", sorted(_ANCHORED_OUTCOMES), ids=str)
def test_calibrated_models_use_the_two_anchor_kappa_form(model_id):
    expected = _ANCHORED_OUTCOMES[model_id]
    anchored = {
        name
        for name, kappa in _kappa_priors(MODEL_REGISTRY[model_id])
        if isinstance(kappa, KappaAnchorPriorParams)
    }

    assert anchored == expected


@pytest.mark.parametrize(
    "model_id", [k for k in MODEL_REGISTRY if k not in _ANCHORED_OUTCOMES], ids=str
)
def test_uncalibrated_models_keep_the_legacy_kappa_form(model_id):
    for name, kappa in _kappa_priors(MODEL_REGISTRY[model_id]):
        assert isinstance(kappa, KappaPriorParams), f"{model_id}.{name}"
