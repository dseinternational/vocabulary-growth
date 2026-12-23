# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Report blocks derived from a fit's manifest, diagnostics and summary tables.

The recorded definition describes the fit that produced the report, rather than
whatever definition is registered today. Stable descriptions live here; fitted
values come from the recorded artefacts. Most helpers print Quarto Markdown for
cells with ``#| output: asis``. Missing artefacts get explicit placeholders where
appropriate; parsing policies differ by artefact type.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from typing import NamedTuple

from dse_research_utils.report.readers import FileRead, nearest_row, read_csv, read_json
from scipy import stats

from vocab_growth.administration_loo import ADMINISTRATION_LABEL
from vocab_growth.fit_artifacts import (
    HardConvergenceStatus,
    diagnostics_assessable,
    diagnostics_scan_completed,
    hard_tier_status,
)
from vocab_growth.glossary import render_model_glossary  # noqa: F401  (re-exported)
from vocab_growth.models.diagnostics_utils import (  # noqa: F401  (re-exported)
    render_convergence_caveats,
)

MANIFEST_FILENAME = "fit_manifest.json"


# Reporting tiers come from the recorded configuration name, not draw counts.
REPORTING_CONFIGS = frozenset({"rep", "rep-hightune", "rep-lite"})

CONFIG_LABELS = {
    "rep": "reporting",
    "rep-hightune": "reporting (high-tune)",
    "rep-lite": "reporting-lite",
    "test": "test",
    "dev": "development",
}


class ReportArtefactError(RuntimeError):
    """An existing report artefact could not be parsed or read.

    Missing and valid empty tables may render as pending output. Damaged files
    must be distinguished from those states.
    """


def _table(directory: str, name: str) -> FileRead:
    """Read a summary CSV, preserving missing, empty and damaged states.

    Parse, decode and read failures raise, except ``empty_document``. A writer
    with no rows can emit a column-less DataFrame as one newline; that records
    no tabulated results rather than a damaged file.
    """
    read = read_csv(os.path.join(directory, f"{name}.csv"))
    if read.status == "invalid" and read.reason != "empty_document":
        raise ReportArtefactError(
            f"{read.path} could not be read ({read.reason}: {read.error_type}). "
            "A damaged artefact is not a fit that has yet to produce one."
        )
    return read


def read_manifest(directory: str = ".") -> dict:
    """Read the fit manifest, or return an empty dict if absent or unreadable.

    Uses Python's tolerant JSON parser because historical manifest writers allow
    non-finite floats as bare ``NaN`` or ``Infinity`` tokens. The strict reader
    used for diagnostics rejects those tokens. This preserves existing report
    behaviour; an empty result does not distinguish absence from parse failure.
    """
    path = os.path.join(directory, MANIFEST_FILENAME)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def _trace_dimensions(directory: str) -> tuple[int | None, int | None]:
    """Chains and draws from the trace header, without loading the posterior."""
    try:
        import h5netcdf
    except ImportError:  # pragma: no cover - h5netcdf is a hard dependency of the reports
        return None, None
    path = os.path.join(directory, "trace.nc")
    if not os.path.isfile(path):
        return None, None
    try:
        with h5netcdf.File(path, "r") as handle:
            posterior = handle["posterior"]
            return (
                posterior.dimensions["chain"].size,
                posterior.dimensions["draw"].size,
            )
    except (OSError, KeyError):
        return None, None


def render_sampling_banner(directory: str = ".") -> None:
    """Print the preliminary-output warning and recorded sampling configuration.

    Read the configuration name from the manifest, as the publication gate does.
    Trace-header chain and draw counts provide additional detail.
    """
    manifest = read_manifest(directory)
    config = (manifest.get("sampling") or {}).get("configuration_name")
    chains, draws = _trace_dimensions(directory)

    if config is None:
        label, approximate = "an unrecorded", True
    else:
        label = CONFIG_LABELS.get(config, config)
        approximate = config not in REPORTING_CONFIGS

    print('::: {.callout-warning title="Warning: Preliminary model output"}')
    print()
    print(
        "This model output is preliminary and likely to change as the model "
        "evolves and further data are received."
    )
    print()
    effort = ""
    if chains is not None and draws is not None:
        effort = f" ({chains:,} chains × {draws:,} draws per chain)"
    print(f"This model was fitted in **{label}** configuration{effort}.")
    if approximate:
        print()
        print(
            "It was **not** fitted at reporting quality, so these results are "
            "more approximate than a full reporting-quality fit."
        )
    print(":::")


# ---------------------------------------------------------------------------
# Priors
# ---------------------------------------------------------------------------

# Match named diagnostics entries to recorded prior fields. Definitions include
# defaults for effects a model may not instantiate, so fields alone are insufficient.
# The kind selects a word-count, ratio, odds, amplitude or other scale reading.
_PRIOR_SPECS: list[tuple[str, str, str, str]] = [
    # (parameter, description, definition field stem, kind)
    ("p_slope_low", "Expected proportion at the low age anchor", "p_slope_low", "words"),
    ("p_slope_hi", "Expected proportion at the high age anchor", "p_slope_hi", "words"),
    ("p_slope_low_u", "Understood proportion at the low age anchor", "p_slope_low_u", "words"),
    ("p_slope_hi_u", "Understood proportion at the high age anchor", "p_slope_hi_u", "words"),
    ("p_slope_low_q", "Production ratio $q$ at the low age anchor", "p_slope_low_q", "ratio"),
    ("p_slope_hi_q", "Production ratio $q$ at the high age anchor", "p_slope_hi_q", "ratio"),
    ("p_slope_low_sign", "Signed ratio at the low age anchor", "p_slope_low_sign", "ratio"),
    ("p_slope_mid_sign", "Signed ratio at the peak anchor", "p_slope_mid_sign", "ratio"),
    ("p_slope_hi_sign", "Signed ratio at the high age anchor", "p_slope_hi_sign", "ratio"),
    # The sampled tent knot need not be the full curve maximum after GP deviations.
    ("peak_unit_sign", "Age of the signed tent's peak anchor (knot)", "peak_unit_sign", "peak"),
    ("ell_unit", "GP length-scale", "ell_unit", "lengthscale"),
    ("ell_unit_u", "GP length-scale, understood", "ell_unit_u", "lengthscale"),
    ("ell_unit_q", "GP length-scale, production ratio $q$", "ell_unit_q", "lengthscale"),
    ("ell_unit_sign", "GP length-scale, signing", "ell_unit_sign", "lengthscale"),
    ("eta", "GP amplitude", "eta_sigma", "amplitude"),
    ("eta_u", "GP amplitude, understood", "eta_u_sigma", "amplitude"),
    ("eta_q", "GP amplitude, production ratio $q$", "eta_q_sigma", "amplitude"),
    ("eta_sign", "GP amplitude, signing", "eta_sign_sigma", "amplitude"),
    ("tau", "Between-study SD", "tau_study_sigma", "odds"),
    ("tau_u", "Between-study SD, understood", "tau_u_sigma", "odds"),
    ("tau_q", "Between-study SD, production ratio $q$", "tau_q_sigma", "odds"),
    ("tau_sign", "Between-study SD, signing", "tau_sign_sigma", "odds"),
    ("tau_subject", "Between-child SD", "tau_subject_sigma", "odds"),
    ("v_total", "Total logit-scale scatter at the young dispersion anchor", "", "vp_total"),
    (
        "subject_variance_share",
        "Share of that scatter attributable to persistent child differences",
        "",
        "vp_share",
    ),
    ("tau_subj_u", "Between-child SD, understood", "tau_subj_u_sigma", "odds"),
    ("tau_subj_q", "Between-child SD, production ratio $q$", "tau_subj_q_sigma", "odds"),
    ("tau_subj_sign", "Between-child SD, signing", "tau_subj_sign_sigma", "odds"),
    ("tau_psi", "Between-study SD of the sign–speech association", "tau_psi_sigma", "odds"),
    # The per-study age-slope sensitivity (#240 item 5); present only in its arms.
    ("tau_slope", "Between-study SD of age slopes", "study_age_slope_sigma", "study_slope"),
    (
        "tau_u_slope",
        "Between-study SD of age slopes, understood",
        "study_age_slope_sigma",
        "study_slope",
    ),
    (
        "tau_q_slope",
        "Between-study SD of age slopes, production ratio $q$",
        "study_age_slope_sigma",
        "study_slope",
    ),
    # Correlation is a scalar definition field, separate from scale-prior blocks.
    (
        "rho_uq",
        "Correlation between a child's understood and $q$ offsets $\\rho_{uq}$",
        "subject_re_correlation_eta",
        "lkj",
    ),
    # A three-effect correlation matrix needs a row for each named marginal.
    (
        "rho_u_sign",
        "Correlation between a child's understood and signed-ratio offsets "
        "$\\rho_{u\\,sign}$",
        "subject_re_correlation_eta",
        "lkj",
    ),
    (
        "rho_sign_q",
        "Correlation between a child's signed-ratio and $q$ offsets "
        "$\\rho_{sign\\,q}$",
        "subject_re_correlation_eta",
        "lkj",
    ),
    # The sex covariate (#324). One row per coefficient, each reading its prior
    # from the one shared field; a model shows only the ones it samples.
    ("beta_sex", "Girl–boy difference", "sex_effect_sigma", "sex"),
    ("beta_sex_u", "Girl–boy difference, understood", "sex_effect_sigma", "sex"),
    ("beta_sex_q", "Girl–boy difference, production ratio $q$", "sex_effect_sigma", "sex"),
    ("beta_sex_sign", "Girl–boy difference, signed ratio", "sex_effect_sigma", "sex"),
    ("log_psi", "Sign–speech association $\\psi$ (log scale)", "log_psi", "log_psi"),
    ("beta_lag", "Cross-lag coefficient $\\beta$", "beta_lag", "lag"),
    # The two lag predictors differ, so their coefficients need separate rows.
    (
        "beta_sign_lag",
        "Sign $\\rightarrow$ speech cross-lag coefficient "
        "$\\beta_{sign\\,lag}$",
        "beta_sign_lag",
        "lag",
    ),
    (
        "log_conc",
        "Dirichlet-Multinomial concentration (log scale)",
        "log_conc",
        "log_concentration",
    ),
    # Separate-dispersion fallback variants add one offset per nested outcome.
    (
        "log_kappa_s_fallback",
        "Dispersion offset, spoken rows with no usable understood count",
        "spoken_fallback_kappa",
        "log_multiplier",
    ),
    (
        "log_kappa_sign_fallback",
        "Dispersion offset, signed rows with no usable understood count",
        "spoken_fallback_kappa",
        "log_multiplier",
    ),
]


def _read_diagnostics(directory: str):
    """This fit's ``diagnostics.csv`` by parameter name, or ``None`` if absent.

    A damaged file raises: the parameters the fit sampled cannot be established.
    """
    read = read_csv(os.path.join(directory, "diagnostics.csv"), index_col=0)
    if read.status == "missing" or read.reason == "empty_document":
        return None
    if read.status == "invalid":
        raise ReportArtefactError(
            f"{read.path} could not be read ({read.reason}: {read.error_type}); "
            "the parameters this fit sampled cannot be established."
        )
    return read.value


def fitted_parameters(directory: str = ".") -> set[str]:
    """Named parameters and deterministics listed in this fit's diagnostics."""
    table = _read_diagnostics(directory)
    return set() if table is None else {str(name) for name in table.index}


def _correlated_block_size(definition: dict) -> int:
    """Dimension of the correlated child-effect block, with a default of two.

    Counts the enabled child-effect flags. Valid correlated definitions require
    every spanned effect. The fallback supports older two-effect manifests.
    """
    size = sum(
        1
        for flag in ("use_subject_re_u", "use_subject_re_q", "use_subject_re_sign")
        if definition.get(flag)
    )
    return size if size >= 2 else 2


def _prior_row(
    parameter: str,
    description: str,
    stem: str,
    kind: str,
    definition: dict,
) -> tuple[str, str, str] | None:
    """One table row, or None when the definition does not carry this prior."""
    n_trials = definition.get("n_trials")
    anchors = definition.get("slope_anchors") or []

    if kind in {"vp_total", "vp_share"}:
        # A variance partition makes the child scale deterministic; its scalar
        # HalfNormal default is not a prior used by the fit.
        partition = definition.get("subject_variance_partition")
        if not partition:
            return None
        if kind == "vp_total":
            mu = partition.get("total_mu", 0.0)
            sigma = partition.get("total_sigma")
            if sigma is None:
                return None
            return (
                description,
                f"LogNormal({mu:g}, {sigma:g})",
                f"median {math.exp(mu):.2f} on the logit variance scale",
            )
        alpha = partition.get("share_alpha")
        beta = partition.get("share_beta")
        if alpha is None or beta is None:
            return None
        median = float(stats.beta.ppf(0.5, alpha, beta))
        return (
            description,
            f"Beta({alpha:g}, {beta:g})",
            f"median {median:.2f}; the remainder is within-child noise ($\\kappa$)",
        )

    if kind == "peak":
        # Beta parameters describe a position between outer signing anchors.
        # They are not ages or a fixed middle knot.
        params = definition.get("sign_peak_prior")
        anchors = definition.get("sign_anchor_ages")
        if not params or not anchors:
            return None
        alpha, beta = params[0], params[1]
        low, high = float(anchors[0]), float(anchors[-1])
        span = high - low
        median = low + float(stats.beta.ppf(0.5, alpha, beta)) * span
        lo = low + float(stats.beta.ppf(0.05, alpha, beta)) * span
        hi = low + float(stats.beta.ppf(0.95, alpha, beta)) * span
        return (
            description,
            f"Beta({alpha:g}, {beta:g}) on its position between "
            f"{low:g} and {high:g} months",
            f"prior median {median:.0f} months, 5–95% {lo:.0f}–{hi:.0f} — "
            "**estimated, not fixed**",
        )

    if kind in {"words", "ratio", "lengthscale"}:
        alpha = definition.get(f"{stem}_alpha")
        beta = definition.get(f"{stem}_beta")
        if alpha is None or beta is None:
            return None
        distribution = f"Beta({alpha:g}, {beta:g})"
        median = float(stats.beta.ppf(0.5, alpha, beta))
        lo = float(stats.beta.ppf(0.05, alpha, beta))
        hi = float(stats.beta.ppf(0.95, alpha, beta))

        if kind == "lengthscale":
            window = definition.get("ell_months_range")
            if not window:
                return description, distribution, "on the unit interval"
            span = window[1] - window[0]
            reading = (
                f"maps to {window[0]:g}–{window[1]:g} months; "
                f"median ≈ {window[0] + median * span:.1f} months"
            )
            return description, distribution, reading

        # Signing carries its own three anchor ages, which are not the understood
        # and q anchors; labelling them with `slope_anchors` would put the signed
        # low anchor at 24 months when the fit places it at 15.
        if stem.endswith("_sign"):
            anchors = definition.get("sign_anchor_ages") or []
        label = description
        if anchors:
            if "low" in stem:
                age = anchors[0]
            elif "mid" in stem and len(anchors) > 2:
                age = anchors[1]
            else:
                age = anchors[-1]
            label = f"{description} ({age:g} months)"
        if kind == "ratio" or not n_trials:
            return label, distribution, f"median {median:.3f}, 5–95% {lo:.3f}–{hi:.3f}"
        return (
            label,
            distribution,
            f"median {median:.3f} ({median * n_trials:.0f} words), "
            f"5–95% {lo:.3f}–{hi:.3f} ({lo * n_trials:.0f}–{hi * n_trials:.0f} words)",
        )

    if kind in {"odds", "amplitude"}:
        sigma = definition.get(stem)
        if sigma is None:
            return None
        # Child-slope and age-varying scale priors become mappings after asdict.
        if isinstance(sigma, Mapping):
            return _subject_scale_row(description, sigma)
        median = float(stats.halfnorm.ppf(0.5, scale=sigma))
        if kind == "amplitude":
            reading = f"median {median:.2f} logits of departure from the straight-line trend"
        else:
            reading = f"median {median:.2f} logits (odds ×{math.exp(median):.2f} at +1 SD)"
        return description, f"HalfNormal({sigma:g})", reading

    if kind == "lkj":
        # Under LKJ(eta) on an n x n matrix, (rho+1)/2 has marginal
        # Beta(eta+(n-2)/2, eta+(n-2)/2). Dimension affects its shape.
        eta = definition.get(stem)
        if eta is None:
            return None
        eta = float(eta)
        shape = eta + (_correlated_block_size(definition) - 2) / 2.0
        lo = float(stats.beta.ppf(0.05, shape, shape)) * 2.0 - 1.0
        hi = float(stats.beta.ppf(0.95, shape, shape)) * 2.0 - 1.0
        if shape == 1.0:
            emphasis = "flat over (-1, 1), so no size of correlation is favoured"
        elif shape > 1.0:
            emphasis = "pulled toward zero, so a correlation has to be evidenced"
        else:
            emphasis = "pushed toward ±1, which favours a strong correlation"
        # `rho_u_sign` -> `u\,sign`, not `u_sign`: a bare underscore inside the
        # subscript braces is a second subscript operator, which is a LaTeX
        # error rather than a cosmetic problem. Matches how the descriptions
        # above write the same symbols.
        symbol = parameter.removeprefix("rho_").replace("_", "\\,")
        return (
            description,
            f"LKJ({eta:g}), i.e. $(\\rho_{{{symbol}}}+1)/2 \\sim$ "
            f"Beta({shape:g}, {shape:g})",
            f"centred on zero and {emphasis}; 5–95% {lo:+.2f} to {hi:+.2f}",
        )

    if kind == "study_slope":
        sigma = definition.get(stem)
        if sigma is None:
            return None
        median = float(stats.halfnorm.ppf(0.5, scale=sigma))
        return (
            description,
            f"HalfNormal({sigma:g})",
            f"median {median:.2f} logits per year of age, zero-sum over studies; "
            "zero is the intercept-only model",
        )

    if kind == "sex":
        sigma = definition.get(stem)
        if sigma is None:
            return None
        hi = 1.598 * float(sigma)  # 89% equal-tailed, centred on zero
        return (
            description,
            f"Normal(0, {sigma:g})",
            f"logit scale, girls minus boys; centred on no difference, 89% "
            f"{-hi:+.2f} to {hi:+.2f} (odds ×{math.exp(-hi):.2f} to ×{math.exp(hi):.2f})",
        )

    if kind == "log_multiplier":
        sigma = definition.get(f"{stem}_sigma")
        if sigma is None:
            return None
        hi = math.exp(1.598 * sigma)  # 89% equal-tailed, centred on zero
        return (
            description,
            f"Normal(0, {sigma:g})",
            f"a multiplier on the shared age-varying $\\kappa$; centred on 1 "
            f"(no separate dispersion), 89% {1 / hi:.2f}–{hi:.2f}",
        )

    if kind == "log_concentration":
        mu = definition.get(f"{stem}_mu")
        sigma = definition.get(f"{stem}_sigma")
        if mu is None or sigma is None:
            return None
        lo = math.exp(mu - 1.645 * sigma)
        hi = math.exp(mu + 1.645 * sigma)
        return (
            description,
            f"Normal({mu:g}, {sigma:g})",
            f"concentration median {math.exp(mu):.0f}, 5–95% {lo:.0f}–{hi:.0f}; "
            "larger means the four-cell counts cluster more tightly around the "
            "predicted composition",
        )

    if kind in {"lag", "log_psi"}:
        mu = definition.get(f"{stem}_mu", 0.0)
        sigma = definition.get(f"{stem}_sigma")
        if sigma is None:
            return None
        if kind == "log_psi":
            reading = (
                f"$\\psi$ prior median {math.exp(mu):.2f}; "
                f"P($\\psi>1$) = {1 - stats.norm.cdf(0, mu, sigma):.3f}"
            )
        else:
            reading = "on the logit scale, per unit of the lag predictor"
        return description, f"Normal({mu:g}, {sigma:g})", reading

    return None



def _subject_scale_row(description: str, spec: Mapping) -> tuple[str, str, str] | None:
    """Summarise a child-slope or age-varying scale prior stored as a mapping.

    These structures cannot be described by the scalar HalfNormal row. Unknown
    mapping structures return ``None``.
    """
    if "tau0_sigma" in spec:
        # VG19: a child intercept and rate, correlated. `(rho + 1) / 2 ~
        # Beta(eta, eta)` is exactly LKJ(eta) for a 2x2, so it is named as LKJ.
        t0 = float(spec["tau0_sigma"])
        t1 = float(spec["tau1_sigma"])
        eta = float(spec.get("rho_eta", 2.0))
        m0 = float(stats.halfnorm.ppf(0.5, scale=t0))
        m1 = float(stats.halfnorm.ppf(0.5, scale=t1))
        return (
            f"{description} — intercept and rate",
            f"HalfNormal({t0:g}) and HalfNormal({t1:g}); "
            f"$\\rho_{{01}} \\sim$ LKJ({eta:g})",
            f"median {m0:.2f} logits at the reference age; rate median "
            f"{m1:.2f} logits per year; correlation centred on zero",
        )
    if "log_ratio_sigma" in spec:
        # Proposal A1: one deviate scaled by a curve through two anchor ages.
        young = float(spec["young_sigma"])
        ratio = float(spec["log_ratio_sigma"])
        ages = spec.get("anchor_ages") or ()
        m = float(stats.halfnorm.ppf(0.5, scale=young))
        where = f" at {ages[0]:g} months" if len(ages) else ""
        return (
            f"{description} — age-varying",
            f"HalfNormal({young:g}); $\\log(\\tau_{{old}}/\\tau_{{young}}) "
            f"\\sim$ Normal(0, {ratio:g})",
            f"median {m:.2f} logits{where}; zero widening is the prior centre",
        )
    return None


#: Diagnostics entries exempt from individual prior rows, with reasons.
#: Non-centred deviates are described through their scales; derived quantities
#: have no separate prior. prior_coverage checks these exemptions.
PRIOR_EXEMPTIONS: tuple[tuple[str, str], ...] = (
    (
        "*_raw",
        "non-centred offset: the prior a reader wants is on the scale that "
        "multiplies it, which carries its own row",
    ),
    (
        "*_z",
        "standard-normal deviate of a non-centred block, reported through its "
        "scale",
    ),
    (
        "derived",
        "deterministic function of sampled parameters, not something a prior is "
        "placed on",
    ),
)

#: Deterministics that appear in ``diagnostics.csv`` alongside the sampled
#: parameters. Named explicitly because the diagnostics table does not
#: distinguish the two, and a coverage check that treated every row as a
#: parameter would demand priors for quantities that have none.
#:
#: The trend stems are the straight-line trajectory written on its natural
#: scale: ``slope``/``intercept`` are the logit-scale line implied by the two
#: anchored proportions, and ``ell`` is the length-scale in months implied by
#: ``ell_unit``. All three are functions of priors that carry their own rows,
#: and each appears once per outcome (``slope_u``, ``ell_q``, and the signed
#: tent's ``slope_up_sign`` / ``slope_dn_sign``).
_OUTCOME_SUFFIXES = ("", "_u", "_q", "_s", "_sign")
_TREND_DETERMINISTICS = frozenset(
    f"{stem}{suffix}"
    for stem in ("slope", "intercept", "ell")
    for suffix in _OUTCOME_SUFFIXES
) | {"slope_up_sign", "slope_dn_sign"}

_DERIVED_PREFIXES = (
    "b0_",
    "b1_",
    "delta_",
    "subject_factor_corr",
    "subject_factor_loadings",
)
#: Names derived in every registered model. Scales and correlations that are
#: sampled in some models and derived in others belong in the definition-based
#: inert set, not in this unconditional exemption.
_DERIVED_NAMES = (
    frozenset(
        {
            # exp(log_psi) and exp(log_conc); both priors are placed and
            # reported on the log scale.
            "psi",
            "conc",
        }
    )
    | _TREND_DETERMINISTICS
)


def _is_exempt(parameter: str) -> str | None:
    """The reason ``parameter`` needs no prior row, or ``None`` if it needs one."""
    if parameter.endswith("_raw"):
        return PRIOR_EXEMPTIONS[0][1]
    if parameter.endswith("_z") or "_z_" in parameter or parameter.startswith("z_"):
        return PRIOR_EXEMPTIONS[1][1]
    if parameter in _DERIVED_NAMES or parameter.startswith(_DERIVED_PREFIXES):
        return PRIOR_EXEMPTIONS[2][1]
    return None


def _dispersion_parameters(present: set[str], field: str) -> list[str]:
    """Names covered by one outcome's dispersion-prior row.

    Graph variables use several stems with outcome suffixes, such as
    ``kappa_min_u`` and ``a_kappa_u``. Matching only a field prefix misses them.
    """
    suffix = field.removeprefix("kappa")  # "", "_u", "_s", "_sign"
    other = {"_u", "_q", "_s", "_sign"} - {suffix}
    return [
        name
        for name in present
        if "kappa" in name
        and (name.endswith(suffix) if suffix else not name.endswith(tuple(other)))
    ]


def prior_coverage(directory: str = ".") -> dict[str, list[str]]:
    """Classify named diagnostics entries as rendered, exempt or uncovered.

    Reads the same manifest and diagnostics as the prior table without building
    a model. Non-empty ``uncovered`` entries identify missing table coverage.
    """
    manifest = read_manifest(directory)
    definition = (manifest.get("model") or {}).get("definition") or {}
    present = fitted_parameters(directory)
    rendered = set(_prior_rows(definition, present)[0])

    covered: list[str] = []
    exempt: list[str] = []
    uncovered: list[str] = []
    for parameter in sorted(present):
        if parameter in rendered:
            covered.append(parameter)
        elif _is_exempt(parameter):
            exempt.append(parameter)
        else:
            uncovered.append(parameter)
    return {"rendered": covered, "exempt": exempt, "uncovered": uncovered}


def _factor_rows(
    definition: dict, present: set[str]
) -> tuple[list[str], list[tuple[str, str, str]]]:
    """Prior rows and covered parameter names for the low-rank child-factor block.

    The block has level and rate scales, loading directions and child scores.
    Loading counts depend on rank; level scales come from the definition while
    rate scales come from its factor specification.
    """
    spec = definition.get("subject_factor")
    if not isinstance(spec, Mapping):
        return [], []

    rank = int(spec.get("rank", 0))
    rows: list[tuple[str, str, str]] = []
    covered: list[str] = []

    scales = (
        ("tau_subj_u_0", "Between-child SD, understood — level", definition.get("tau_subj_u_sigma")),
        ("tau_subj_u_1", "Between-child SD, understood — rate", spec.get("tau1_u_sigma")),
        ("tau_subj_q_0", "Between-child SD, ratio $q$ — level", definition.get("tau_subj_q_sigma")),
        ("tau_subj_q_1", "Between-child SD, ratio $q$ — rate", spec.get("tau1_q_sigma")),
    )
    reference = spec.get("ref_age_months")
    for parameter, description, sigma in scales:
        if not isinstance(sigma, (int, float)):
            # A level scale that is itself a block belongs to a different
            # structure; say nothing rather than describe the wrong one.
            continue
        if present and parameter not in present:
            continue
        median = float(stats.halfnorm.ppf(0.5, scale=sigma))
        if parameter.endswith("_1"):
            reading = f"median {median:.2f} logits per year of age"
        else:
            where = f" at {reference:g} months" if isinstance(reference, (int, float)) else ""
            reading = f"median {median:.2f} logits{where} (odds ×{math.exp(median):.2f} at +1 SD)"
        rows.append((description, f"HalfNormal({sigma:g})", reading))
        covered.append(parameter)

    # The first anchor row is e_0, so the second row's first coordinate is
    # exactly the level correlation. Its prior needs no approximation.
    if rank >= 2 and (not present or "rho_uq_raw" in present):
        eta = float(spec.get("rho_uq_eta", 2.0))
        lo = float(stats.beta.ppf(0.05, eta, eta)) * 2.0 - 1.0
        hi = float(stats.beta.ppf(0.95, eta, eta)) * 2.0 - 1.0
        rows.append(
            (
                "Correlation between a child's understood and $q$ levels "
                "$\\rho_{uq}$",
                f"LKJ({eta:g}), i.e. $(\\rho_{{uq}}+1)/2 \\sim$ Beta({eta:g}, {eta:g})",
                "centred on zero and pulled toward it, so a correlation has to be "
                f"evidenced; 5–95% {lo:+.2f} to {hi:+.2f}. The same prior VG20 "
                "places on the same quantity, so the two are comparable",
            )
        )
        covered.extend(["rho_uq_raw", "rho_uq"])
    elif rank == 1:
        # Rank 1 gives every child one deviate scaled four ways, so every
        # implied correlation is exactly +/-1 and no prior over (-1, 1) can be
        # placed on one. Said rather than omitted: a reader who finds `rho_uq`
        # in the diagnostics and no row for it would reasonably assume the table
        # had lost one.
        rows.append(
            (
                "Correlation between a child's understood and $q$ levels "
                "$\\rho_{uq}$",
                "none — $\\pm 1$ by construction at rank 1",
                "one latent dimension makes every child's four effects one "
                "deviate scaled four ways, so the correlations are degenerate "
                "and only their signs are estimated",
            )
        )
        covered.append("rho_uq")

    loadings = sorted(p for p in present if p.startswith("subject_factor_w_"))
    if loadings or not present:
        # Normalised non-anchor rows retain a prior-only magnitude. Keep the
        # current parameterisation; its alternative sampled less well in the
        # investigation recorded in issue #266, finding 5.
        anchors = sum(1 for name in loadings if name.endswith(("22", "32")))
        rows.append(
            (
                f"Loading directions ({len(loadings) or 'rank-dependent'} sampled entries)",
                "HalfNormal(1) on a remaining anchor diagonal, Normal(0, 1) elsewhere",
                f"{anchors} anchor entr{'y' if anchors == 1 else 'ies'} fix the "
                "rotation and each factor's sign; rows are normalised to unit "
                "length, so $\\tau$ carries the whole marginal scale and one "
                "magnitude per row is prior-only",
            )
        )
        covered.extend(loadings)

    if not present or "subject_factor_z" in present:
        rows.append(
            (
                f"Per-child factor scores $z$ (rank {rank})" if rank else "Per-child factor scores $z$",
                "Normal(0, I)",
                "standard normal by construction; the scale lives in the loadings",
            )
        )
        covered.append("subject_factor_z")

    if rows and rank >= 2:
        # A remaining unconstrained direction has a uniform angle in two
        # dimensions. Its projection has an arcsine distribution. For a
        # direction uniform on the three-dimensional sphere the projection
        # is uniform. Fixing the sign of the last anchor preserves these
        # marginal distributions.
        induced = (
            "arcsine on $(-1, 1)$ at rank 2"
            if rank == 2 else "uniform on $(-1, 1)$ at rank 3"
        )
        rows.append((
            "The other five implied correlations",
            induced,
            "These correlations follow from the loading directions and are not separately chosen.",
        ))
    return covered, rows


def _prior_rows(
    definition: dict, present: set[str]
) -> tuple[list[str], list[tuple[str, str, str]]]:
    """Every priors-table row for this definition, and the parameters they cover.

    Split out of :func:`render_priors_table` so :func:`prior_coverage` can ask
    what the table would say without printing it.
    """
    covered: list[str] = []
    rows: list[tuple[str, str, str]] = []

    factor_covered, factor_rows = _factor_rows(definition, present)
    # A factor block reports the two level scales under their own names, so the
    # parent's scalar rows would restate them; and under a variance partition the
    # child scale is a deterministic function of the budget, so its own prior
    # never enters the model.
    inert = set(factor_covered)
    if definition.get("subject_variance_partition"):
        inert.add("tau_subject")
    if factor_rows:
        inert.update({"tau_subj_u", "tau_subj_q"})

    for parameter, description, stem, kind in _PRIOR_SPECS:
        if parameter in inert:
            continue
        if present and parameter not in present:
            continue
        # Without diagnostics the definition decides: only a model with a signing
        # child effect has the two signing correlations.
        if (
            not present
            and parameter in {"rho_u_sign", "rho_sign_q"}
            and not definition.get("use_subject_re_sign")
        ):
            continue
        row = _prior_row(parameter, description, stem, kind, definition)
        if row is not None:
            rows.append(row)
            covered.append(parameter)
            # A subject-scale field holding a block renders one row for the
            # block, so the row accounts for the block's own parameters. The
            # two blocks name them differently: VG19's child slope emits
            # `{name}_0`, `_1` and `_rho`, while Proposal A1's age-varying scale
            # emits `log_{name}_ratio` -- a prefix rule alone finds only the
            # first.
            if isinstance(definition.get(stem), Mapping):
                covered.extend(
                    name
                    for name in present
                    if name.startswith(f"{parameter}_")
                    or name == f"log_{parameter}_ratio"
                )

    # Named correlation rows cover the sampled LKJ matrix. Require a rendered
    # marginal so an unreported future matrix still fails coverage.
    if "subject_re_corr" in present and any(
        name.startswith("rho_") for name in covered
    ):
        covered.append("subject_re_corr")

    # A variance partition derives the young child scale but an age-varying
    # variant still samples its old/young scale ratio.
    scale_spec = definition.get("tau_subject_sigma")
    if (
        definition.get("subject_variance_partition")
        and isinstance(scale_spec, Mapping)
        and "log_ratio_sigma" in scale_spec
        and (not present or "log_tau_subject_ratio" in present)
    ):
        ratio_sigma = float(scale_spec["log_ratio_sigma"])
        ages = scale_spec.get("anchor_ages") or ()
        span = f" between {ages[0]:g} and {ages[1]:g} months" if len(ages) == 2 else ""
        rows.append(
            (
                "Between-child SD — age-varying ratio",
                f"$\\log(\\tau_{{old}}/\\tau_{{young}}) \\sim$ Normal(0, {ratio_sigma:g})",
                f"the young-anchor scale is the variance partition's{span}; zero "
                "widening is the prior centre, and dispersion is held flat in age",
            )
        )
        covered.extend(
            name for name in ("log_tau_subject_ratio", "tau_subject_old") if name in present
        )

    rows.extend(factor_rows)
    covered.extend(factor_covered)
    # An inert parameter is a *positive* statement, not a gap: the model makes it
    # a deterministic function of something else, and the rows that replaced it
    # are in the table. Counting it as covered is what keeps the coverage check
    # from demanding a prior that does not exist.
    covered.extend(name for name in inert if name in present)

    # The same conditioning the headline dispersion row applies (#234, #240):
    # kappa is count dispersion at an age, so it is a between-child quantity
    # only where the outcome's mean carries no child effect. Where it does,
    # kappa is the residual spread between one child's own same-age
    # administrations and `tau_subject` is what separates children -- calling it
    # between-child spread there hands kappa the child scale's job, which is the
    # error the headline row was corrected for and this cell kept repeating.
    # Keyed by definition field because the conditioning is per outcome: the
    # nested spoken mean is p_u * q, so its kappa is within-child only when both
    # sides carry a child effect. An empty `present` means the fitted parameters
    # could not be read, and the marginal wording is the conservative reading.
    child_scales_for_field = {
        "kappa": {"tau_subject"},
        "kappa_u": {"tau_subj_u"},
        "kappa_s": {"tau_subj_u", "tau_subj_q"},
        "kappa_sign": {"tau_subj_sign"},
    }
    for field in ("kappa", "kappa_u", "kappa_s", "kappa_sign"):
        kappa = definition.get(field)
        if not isinstance(kappa, dict):
            continue
        ages = kappa.get("anchor_ages") or []
        outcome = {
            "kappa_u": ", understood",
            "kappa_s": ", spoken",
            "kappa_sign": ", signed",
        }.get(field, "")
        form = (
            f"anchored at {' and '.join(f'{a:g}' for a in ages)} months"
            if ages
            else "intercept-and-slope form"
        )
        conditional = bool(present) and child_scales_for_field[field] <= present
        reading = (
            "larger $\\kappa$ means *less* within-child spread between same-age "
            "administrations"
            if conditional
            else "larger $\\kappa$ means *less* spread across same-age administrations"
        )
        rows.append((f"Dispersion $\\kappa${outcome}", form, reading))
        covered.extend(_dispersion_parameters(present, field))

    return covered, rows


def render_priors_table(directory: str = ".") -> None:
    """Print recognised priors from the fit's recorded definition.

    Give proportion priors a reference word-count scale and random-effect scales
    an odds reading. If diagnostics entries are available, use them to select
    fitted parameters and warn about missing coverage. Without them, recognised
    definition fields supply the fallback rows.
    """
    manifest = read_manifest(directory)
    definition = (manifest.get("model") or {}).get("definition") or {}
    if not definition:
        print(
            "_No fit manifest for this fit (`fit_manifest.json` absent), so the "
            "priors cannot be read from the fitted definition._"
        )
        return

    present = fitted_parameters(directory)
    covered, rows = _prior_rows(definition, present)

    if not rows:
        print("_This fit's manifest records no recognised prior fields._")
        return

    print("| Parameter | Prior | Reading |")
    print("| --- | --- | --- |")
    for label, distribution, reading in rows:
        # A code span prints math markup literally.
        shown = distribution if "$" in distribution else f"`{distribution}`"
        print(f"| {label} | {shown} | {reading} |")
    print()
    n_trials = definition.get("n_trials")
    caption = ": Priors as recorded in this fit's `fit_manifest.json`."
    if n_trials:
        caption += f" Word counts are against the {n_trials:,}-word reference inventory."
    print(caption)

    # Report missing prior coverage rather than silently omitting parameters.
    uncovered = sorted(
        parameter
        for parameter in present
        if parameter not in set(covered) and not _is_exempt(parameter)
    )
    if uncovered:
        print()
        print(
            "::: {.callout-warning title=\"Incomplete priors table\"}\n\n"
            "This fit sampled "
            + ", ".join(f"`{name}`" for name in uncovered)
            + ", for which this table has no row. The priors in force are the "
            "ones the model definition records; the gap is in the table, not in "
            "the fit.\n:::"
        )


def render_model_at_a_glance(directory: str = ".") -> None:
    """Print the model's structural facts, read from the fitted definition."""
    manifest = read_manifest(directory)
    definition = (manifest.get("model") or {}).get("definition") or {}
    data = manifest.get("data") or {}
    if not definition:
        print("_No fit manifest for this fit, so the model summary cannot be read._")
        return

    population = {"ds": "children with Down syndrome", "td": "typically-developing children"}.get(
        definition.get("population"), definition.get("population", "unrecorded")
    )
    items: list[tuple[str, str]] = [("Population", population)]

    n_trials = definition.get("n_trials")
    if n_trials:
        items.append(("Reference inventory", f"{n_trials:,} words"))

    anchors = definition.get("slope_anchors")
    if anchors:
        items.append(("Age anchors", " and ".join(f"{a:g}" for a in anchors) + " months"))

    domain = definition.get("gp_domain_months")
    if domain:
        items.append(("Modelled age range", f"{domain[0]:g}–{domain[1]:g} months"))

    # Definition defaults can describe effects the graph never instantiates.
    # Named diagnostics entries establish which effects this fit reports.
    present = fitted_parameters(directory)
    hierarchy = []
    study_effects = {
        "tau": "study",
        "tau_u": "study, on understood",
        "tau_q": "study, on the production ratio $q$",
        "tau_sign": "study, on signing",
    }
    child_effects = {
        "tau_subject": "child",
        "tau_subj_u": "child, on understood",
        "tau_subj_q": "child, on the production ratio $q$",
        "tau_subj_sign": "child, on signing",
    }
    for group in (study_effects, child_effects):
        found = [label for name, label in group.items() if name in present]
        if found:
            hierarchy.extend(found)
    items.append(
        (
            "Random intercepts",
            "; ".join(hierarchy)
            if hierarchy
            else "none — study and repeated-child effects are not modelled here",
        )
    )

    anchor_age = definition.get("gp_anchor_age_months")
    if anchor_age:
        items.append(("GP anchor", f"{anchor_age:g} months"))

    clamp = definition.get("clamp_mean_above_hi_anchor")
    if clamp:
        clamp_text = {
            "q_only": "the production ratio $q$ only",
            True: "all means",
        }.get(clamp, str(clamp))
        items.append(("Mean held level above the high anchor", clamp_text))

    # Which outcomes this fit actually has, so a comprehension-only model is not
    # told it reports spoken vocabulary. VG02 and VG04 both were: the query
    # grid's maximum was labelled "spoken to N months" unconditionally.
    outcomes = set(data.get("observed_outcome_counts") or {})
    caps = []
    understood_cap = definition.get("report_max_age_understood")
    signed_cap = definition.get("report_max_age_signed")
    if understood_cap and "understood" in outcomes:
        caps.append(f"understood and ratios to {understood_cap:g} months")
    if signed_cap and "signed" in outcomes:
        caps.append(f"signed to {signed_cap:g} months")
    ages_query = definition.get("ages_query")
    if ages_query:
        furthest = max(ages_query)
        if caps and "spoken" in outcomes:
            caps.append(f"spoken to {furthest:g} months")
        elif not caps:
            caps.append(f"to {furthest:g} months")
    if caps:
        items.append(("Reported ages", "; ".join(caps)))

    rows = data.get("rows")
    if rows:
        items.append(("Observations in the fitted frame", f"{rows:,}"))
    counts = data.get("observed_outcome_counts")
    if isinstance(counts, dict) and counts:
        items.append(
            (
                "Outcome rows",
                ", ".join(f"{k} {v:,}" for k, v in counts.items()),
            )
        )

    print('::: {.callout-note title="Model at a glance"}')
    print()
    for label, value in items:
        print(f"- **{label}:** {value}")
    print()
    print(":::")


# ---------------------------------------------------------------------------
# Headline quantities
# ---------------------------------------------------------------------------

# Derive headline quantities from the fit's tables. Crossings of median curves
# are point readings, not medians of per-draw crossing ages; disclose that scope.
_OUTCOME_LABELS = {
    "u": "words understood",
    "s": "words spoken",
    "sign": "words signed",
    None: "words",
}


def _read(directory: str, name: str):
    """Read a non-empty summary table, or return ``None`` if absent or empty.

    Damaged files raise through :func:`_table`. Absence alone does not establish
    whether the engine supports the artefact.
    """
    read = _table(directory, name)
    if read.status != "present":
        return None
    return read.value if not read.value.empty else None


def _peak_row(frame, column: str):
    """The row where `column` is largest, or None."""
    if frame is None or column not in frame:
        return None
    return frame.loc[frame[column].idxmax()]


def _first_crossing(frame, column: str, threshold: float):
    """First age at which `column` reaches `threshold`, by linear interpolation."""
    if frame is None or column not in frame or "age_months" not in frame:
        return None
    values = frame[column].to_numpy()
    ages = frame["age_months"].to_numpy()
    above = values >= threshold
    if not above.any() or above[0]:
        return None
    i = int(above.argmax())
    v0, v1 = values[i - 1], values[i]
    if v1 == v0:
        return float(ages[i])
    return float(ages[i - 1] + (threshold - v0) * (ages[i] - ages[i - 1]) / (v1 - v0))


def render_headline_quantities(directory: str = ".") -> None:
    """Print the model's headline quantities as a table computed from its own tables.

    Silent about anything this engine did not write, so a univariate model does
    not advertise a production ratio and a model without random effects does not
    report a between-study scale.
    """
    rows: list[tuple[str, str, str]] = []

    for suffix in (None, "u", "s", "sign"):
        stem = "expected_learning_rate" if suffix is None else f"expected_learning_rate_{suffix}"
        frame = _read(directory, stem)
        peak = _peak_row(frame, "median_rate")
        if peak is None:
            continue
        label = _OUTCOME_LABELS[suffix]
        # A maximum on the first or last grid age says only that the peak was
        # not located *within* the reported range — the true peak lies at or
        # beyond its edge — so it must not be reported as "fastest growth at
        # age X" (#234).
        peak_position = frame["median_rate"].idxmax()
        at_boundary = peak_position in (frame.index[0], frame.index[-1])
        peak_info = _read(directory, f"{stem}_peak")
        if at_boundary:
            rows.append(
                (
                    f"Growth rate in {label}",
                    f"highest estimated rate ({peak['median_rate']:.1f} "
                    f"words/month) occurs at the boundary of the reported "
                    f"range ({peak['age_months']:.0f} months); the peak age is "
                    "not located within it",
                    f"rate {peak['ci_lo']:.1f} – {peak['ci_hi']:.1f}",
                )
            )
        elif peak_info is not None and "peak_age_median_months" in peak_info:
            info = peak_info.iloc[0]
            share = float(info.get("boundary_draw_share", 0.0))
            share_note = (
                f"; {share:.0%} of draws peak at the range edge" if share >= 0.05 else ""
            )
            rows.append(
                (
                    f"Maximum median growth rate in {label}",
                    f"{peak['median_rate']:.1f} words/month around "
                    f"{peak['age_months']:.0f} months",
                    f"draw-wise peak age {info['peak_age_ci_lo_months']:.0f} – "
                    f"{info['peak_age_ci_hi_months']:.0f} months; rate "
                    f"{peak['ci_lo']:.1f} – {peak['ci_hi']:.1f}{share_note}",
                )
            )
        else:
            # A fit predating the draw-wise peak table: the age is read off the
            # median curve and carries no location uncertainty.
            rows.append(
                (
                    f"Fastest growth in {label}",
                    f"{peak['median_rate']:.1f} words/month at "
                    f"{peak['age_months']:.0f} months (age read off the median "
                    "curve; refit for peak-age uncertainty)",
                    f"rate {peak['ci_lo']:.1f} – {peak['ci_hi']:.1f}",
                )
            )

    gap = _read(directory, "comprehension_production_gap")
    peak = _peak_row(gap, "gap_median")
    if peak is not None:
        rows.append(
            (
                "Largest gap between words understood and spoken",
                f"{peak['gap_median']:.0f} words at {peak['age_months']:.0f} months",
                f"{peak['ci_lo']:.0f} – {peak['ci_hi']:.0f}",
            )
        )

    q = _read(directory, "posterior_summary_q")
    crossing = _first_crossing(q, "q_median", 0.5)
    if crossing is not None:
        rows.append(
            (
                "Age at which half the understood words are also spoken",
                f"{crossing:.0f} months",
                "read off the median curve",
            )
        )

    # The exported factor holds the denominator fixed and uses Binomial
    # variance at the fitted mean as its baseline. A child effect can account
    # for some variation separately on one outcome but not on another.
    present = fitted_parameters(directory)
    child_scales_for_suffix = {
        None: {"tau_subject"},
        "u": {"tau_subj_u"},
        "s": {"tau_subj_u", "tau_subj_q"},
        "sign": {"tau_subj_sign"},
    }
    for suffix in (None, "u", "s", "sign"):
        stem = "posterior_kappa" if suffix is None else f"posterior_kappa_{suffix}"
        kappa = _read(directory, stem)
        if kappa is None or "vif_median" not in kappa:
            continue
        label_stem = (
            "Residual variance inflation after child effects"
            if child_scales_for_suffix[suffix] <= present
            else "Variance inflation across administrations"
        )
        label = f"{label_stem}, {_OUTCOME_LABELS[suffix]}"
        trend = _read(directory, f"{stem}_trend")
        if trend is not None and "p_widens" in trend:
            info = trend.iloc[0]
            rows.append(
                (
                    label,
                    f"{info['vif_young_median']:.1f}× at "
                    f"{info['age_young_months']:.0f} months, "
                    f"{info['vif_old_median']:.1f}× at "
                    f"{info['age_old_months']:.0f} months",
                    f"older/younger ratio {info['vif_ratio_median']:.2f} "
                    f"({info['vif_ratio_ci_lo']:.2f} to "
                    f"{info['vif_ratio_ci_hi']:.2f}), "
                    f"P(older factor > younger factor) = {info['p_widens']:.2f}",
                )
            )
        else:
            first, last = kappa.iloc[0], kappa.iloc[-1]
            rows.append(
                (
                    label,
                    f"{first['vif_median']:.1f}× at {first['age_months']:.0f} months, "
                    f"{last['vif_median']:.1f}× at {last['age_months']:.0f} months",
                    "endpoint medians only",
                )
            )

    if not rows:
        print("_This fit writes none of the summary tables this block reads._")
        return

    print("| Quantity | Estimate | 89% interval |")
    print("| --- | --- | --- |")
    for label, estimate, interval in rows:
        print(f"| {label} | {estimate} | {interval} |")
    print()
    print(
        ": Rates and gaps use the interval at the stated age. The crossing age "
        "comes from the median curve. Variance inflation compares count variance "
        "with Binomial variance at the same mean and fixed reference denominator. "
        "The spread in word counts also depends on the mean and denominator."
    )


def _child_slope_blocks(frame) -> list[tuple[str, float, float, float]]:
    """Read plug-in intercept, rate and within-outcome correlation summaries.

    Child-slope traces retain reference-age scale aliases. A table must label
    those aliases with the reference age. Only named scalar correlations are
    supported here; factor-model matrix entries are not inferred from names.
    """
    column = next((c for c in ("mean", "Mean", "median") if c in frame.columns), None)
    if column is None:
        return []
    blocks = []
    for name in ("tau_subject", "tau_subj_u", "tau_subj_q"):
        needed = (f"{name}_0", f"{name}_1", f"{name}_rho")
        if not all(key in frame.index for key in needed):
            continue
        blocks.append((
            name,
            float(frame.loc[f"{name}_0", column]),
            float(frame.loc[f"{name}_1", column]),
            float(frame.loc[f"{name}_rho", column]),
        ))
    return blocks


def _slope_scale_ages(manifest: dict, ref_age: float) -> list[float]:
    """Ages to evaluate an age-varying child scale at, inside the reporting cap.

    Both scales here belong to comprehension or to a ratio of it, so both take
    the comprehension cap; reporting either past it would quote a between-child
    spread at an age the model declines to report a mean for.
    """
    definition = (manifest.get("model") or {}).get("definition") or {}
    ages = [float(a) for a in (definition.get("ages_query") or [])]
    if not ages:
        return []
    cap = definition.get("report_max_age_understood")
    if cap is not None:
        ages = [a for a in ages if a <= float(cap)]
    if not ages:
        return []
    ages = sorted(set(ages))
    lo, hi = ages[0], ages[-1]
    # Four evenly spaced grid ages plus the reference age, which is where tau0
    # is read and so has to appear even when the spacing would miss it.
    n = len(ages)
    span = max(n - 1, 1)
    picked = {ages[round(i * span / 3)] for i in range(4)}
    if lo <= float(ref_age) <= hi:
        picked.add(float(ref_age))
    return sorted(picked)


def render_variation_table(directory: str = ".") -> None:
    """Print random-effect scales with odds readings.

    Label child-slope aliases with their reference age. Where named slope-block
    summaries are available, also show age-varying scales evaluated at plug-in
    parameter summaries, without claiming posterior intervals.
    """
    read = read_csv(os.path.join(directory, "diagnostics.csv"), index_col=0)
    if read.status == "missing" or read.reason == "empty_document":
        return
    if read.status == "invalid":
        print(
            "_The diagnostics table for this fit could not be read "
            f"(`{read.reason}`), so the between-group scales are not shown._"
        )
        return
    frame = read.value

    labels = {
        "tau": "Between studies",
        "tau_u": "Between studies, understood",
        "tau_q": "Between studies, production ratio $q$",
        "tau_sign": "Between studies, signing",
        "tau_subject": "Between children",
        "tau_subj_u": "Between children, understood",
        "tau_subj_q": "Between children, production ratio $q$",
        "tau_subj_sign": "Between children, signing",
        "tau_psi": "Between studies, sign–speech association",
    }
    column = next((c for c in ("mean", "Mean", "median") if c in frame.columns), None)
    if column is None:
        return

    manifest = read_manifest(directory)
    definition = (manifest.get("model") or {}).get("definition") or {}
    # The factor model keeps its reference age inside the factor block.
    ref_age = definition.get("subject_slope_ref_age_months") or (
        definition.get("subject_factor") or {}
    ).get("ref_age_months")
    slope_names = {
        name for name in labels if f"{name}_1" in frame.index and f"{name}_0" in frame.index
    }
    if slope_names and ref_age is not None:
        for name in slope_names:
            labels[name] = f"{labels[name]} (at {float(ref_age):g} months)"

    rows = [
        (label, float(frame.loc[name, column]))
        for name, label in labels.items()
        if name in frame.index
    ]
    if not rows:
        return

    print("| Source of variation | SD (logits) | A child or study 1 SD above average |")
    print("| --- | --- | --- |")
    for label, value in sorted(rows, key=lambda r: -r[1]):
        print(f"| {label} | {value:.2f} | ×{math.exp(value):.1f} the odds |")
    print()
    caption = (
        ": Posterior means of the random-effect scales, read from `diagnostics.csv`. "
        "Larger means that group differs more from the population average."
    )
    if slope_names:
        caption += (
            " This model gives each child a **rate** as well as an offset, so its "
            "between-child scales are the spread at the reference age only — they "
            "are aliases for $\\tau_0$, not a single spread that holds at every age."
        )
    blocks = _child_slope_blocks(frame)
    ages = _slope_scale_ages(manifest, float(ref_age)) if blocks and ref_age else []
    if ages:
        caption += " The table below gives the rest."
    print(caption)

    if not ages:
        if slope_names and not blocks:
            print()
            print(
                "_The age-varying between-child scale is not tabulated for this "
                "model: it needs the within-outcome offset-rate correlation as a "
                "named scalar, and this fit records it only inside a correlation "
                "matrix._"
            )
        return

    print()
    print("| Source of variation | " + " | ".join(f"{a:g} mo" for a in ages) + " |")
    print("| --- |" + " --- |" * len(ages))
    for name, tau0, tau1, rho01 in blocks:
        cells = []
        for age in ages:
            d = (age - float(ref_age)) / 12.0
            variance = tau0**2 + 2.0 * rho01 * tau0 * tau1 * d + (tau1 * d) ** 2
            cells.append(f"{math.sqrt(max(variance, 0.0)):.2f}")
        label = labels[name].split(" (at ")[0]
        print(f"| {label} | " + " | ".join(cells) + " |")
    print()
    print(
        ": Between-child SD in logits at each age, as "
        "$\\sqrt{\\tau_0^2 + 2\\rho_{01}\\tau_0\\tau_1 D + \\tau_1^2 D^2}$ with $D$ the "
        f"distance from the {float(ref_age):g}-month reference age in years. **Plug-in, "
        "not a posterior summary**: it is evaluated at the posterior means of "
        "$\\tau_0$, $\\tau_1$ and $\\rho_{01}$ rather than draw by draw, so it "
        "carries no interval and is not the posterior mean of the SD. Ages stop at "
        "the comprehension reporting cap, because both scales belong to "
        "comprehension or to a ratio of it."
    )


class HeldOutCheck(NamedTuple):
    """One of the project's held-out checks, and the registered models it scores."""

    script: str
    models: frozenset[str]
    description: str


#: Held-out checks available for each registered model. Coverage is checked
#: against each script's own model list by tests/test_report_cells.py.
HELD_OUT_CHECKS: tuple[HeldOutCheck, ...] = (
    HeldOutCheck(
        "scripts/kfold_loso.py",
        frozenset(
            {
                "vg07", "vg08", "vg09", "vg10", "vg19", "vg20", "vg22",
                "vg11", "vg12", "vg21", "vg23", "vg26",
            }
        ),
        "refits the model with each fold's children removed from the likelihood "
        "and scores their counts with the unseen children's effects integrated "
        "over their fitted distribution (for the typically developing reference "
        "models, `--holdout-unit study` holds out a whole study instead and "
        "integrates its offset the same way)",
    ),
    HeldOutCheck(
        "scripts/loso_compare.py",
        frozenset({"vg07", "vg08", "vg09"}),
        "approximates leave-one-child-out from the fitted model's draws by "
        "importance sampling, without refitting, and so carries Pareto "
        "diagnostics of its own",
    ),
    HeldOutCheck(
        "scripts/wave_forward_score.py",
        frozenset({"vg16", "vg25"}),
        "refits the model with each fold's children's later waves held out and "
        "scores them, against the same model with its cross-lag removed "
        "(`--holdout-unit child` holds out the whole child instead)",
    ),
)


_NUMBER_WORDS = {2: "two", 3: "three"}


def held_out_checks_for(model_id: str) -> tuple[HeldOutCheck, ...]:
    """The held-out checks that can score registered model ``model_id``."""
    key = model_id.lower()
    return tuple(check for check in HELD_OUT_CHECKS if key in check.models)


def _held_out_check_sentence(manifest: dict) -> str:
    """Which held-out checks cover the fit on this page, read from its manifest.

    Every check scores a *registered* model, so a sensitivity arm -- the same
    ``model_id`` under a different ``config_name`` -- is told that rather than
    being credited with a check that never fits it.
    """
    recorded = manifest.get("model") or {}
    model_id = str(recorded.get("model_id") or "").lower()
    if not model_id:
        return (
            "Which of the project's held-out checks covers this model cannot be "
            "read without the fit manifest."
        )
    checks = held_out_checks_for(model_id)
    if not checks:
        return (
            "**None of the project's held-out checks covers this model yet**, so "
            "nothing in the project scores how well it predicts a child it has "
            "not seen."
        )
    described = [f"`{check.script}`, which {check.description}" for check in checks]
    if len(described) == 1:
        sentence = f"For this model that check is {described[0]}."
    else:
        sentence = (
            f"For this model there are {_NUMBER_WORDS.get(len(described), len(described))}: "
            + "; ".join(described[:-1])
            + f"; and {described[-1]}."
        )
    from vocab_growth.models.definitions import MODEL_REGISTRY

    registered = MODEL_REGISTRY.get(model_id)
    config_name = recorded.get("config_name")
    if registered is not None and config_name and config_name != registered.config_name:
        sentence += (
            " They score the registered model, not this sensitivity arm, so their "
            "results do not describe this fit."
            if len(described) > 1
            else " It scores the registered model, not this sensitivity arm, so its "
            "results do not describe this fit."
        )
    return (
        sentence
        + " Results, where a check has been run, are written to the comparisons "
        "output rather than to this page."
    )


def render_loo_section(directory: str = ".") -> None:
    """Render stored leave-one-out scores and their importance-sampling diagnostics.

    The outcome label distinguishes a single-outcome model (``all``) from a
    multi-outcome model reporting only its conditional spoken score.
    Nested expressive terms condition on observed comprehension; holding out one
    term is therefore a different prediction question from holding out all
    factors of an administration. Composition terms only enter the latter.

    Report missing or invalid summaries explicitly. Pareto diagnostics assess
    the approximation, not generalisation to a new child or study.
    """
    import pandas as pd

    read = read_csv(os.path.join(directory, "loo_summary.csv"))
    if read.status == "missing":
        print(
            "_No leave-one-out summary for this fit (`loo_summary.csv` absent — "
            "it was added on 2026-08-16, so fits made before then need a refit "
            "to produce it)._"
        )
        return
    if read.status == "invalid":
        print(
            "_The leave-one-out summary for this fit could not be read "
            f"(`{read.reason}`)._"
        )
        return
    table = read.value
    if table.empty:
        print("_The leave-one-out summary for this fit is empty._")
        return

    parameters = fitted_parameters(directory)
    # Lagged models and single-outcome models both report one row. Only the
    # latter holds out every observed outcome for that administration.
    labels = set(table.get("outcome", pd.Series(dtype=str)).astype(str))
    scale_sentences = (
        "`elpd_loo` is that estimate on the log scale: **higher is better**, "
        "and it is only meaningful when compared with another model fitted to "
        "the same observations — it has no absolute interpretation on its own. "
        "`p_loo` is the effective number of parameters, a measure of how much "
        "flexibility the fit is using.\n"
    )
    if len(table) == 1 and not labels:
        print("This summary does not name its held-out unit. " + scale_sentences)
    elif len(table) == 1 and labels.isdisjoint({"all", ADMINISTRATION_LABEL}):
        label = next(iter(labels))
        print(
            f"This row scores the **{label}** likelihood term. "
            "The model retains the other observed outcomes and any observed history "
            "used as predictors. A score for a complete administration or for a later "
            "assessment of the same child answers a different question. " + scale_sentences
        )
    elif len(table) == 1:
        print(
            "Leave-one-out cross-validation estimates how well this model would "
            "predict an observation it had not seen. An observation here is a single "
            "**administration** of a checklist — repeated administrations of the "
            "same child are separate observations — so this is "
            "leave-one-administration-out: it scores prediction of another "
            "administration like those in the frame, possibly from a child or study "
            "the model has already seen, not generalisation to a new child or "
            "study. " + scale_sentences
        )
    else:
        # `emit_loo_summary` writes the label into an `outcome` column -- the
        # name predates there being anything in the table that is not one.
        has_administration_row = ADMINISTRATION_LABEL in labels
        print(
            "Leave-one-out cross-validation estimates how well this model would "
            "predict an observation it had not seen. This model carries a separate "
            "likelihood term for each outcome, and the table below reports a "
            "separate estimate for each of them, so **each per-outcome row is "
            "leave-one-likelihood-term-out for that outcome, not "
            "leave-one-administration-out**. The difference is not a technicality "
            "here, because the expressive outcomes are nested inside "
            "comprehension: the trial count of the spoken (and, where present, "
            "signed) likelihood on a row *is* that administration's observed "
            "words-understood count. Holding out a spoken term therefore scores "
            "prediction of the spoken count **conditional on the same "
            "administration's observed comprehension**, which is a conditional "
            "estimand rather than the prediction of a withheld administration. "
            "And on a paired row, holding out the understood term leaves that "
            "same observed comprehension count in the spoken term's denominator, "
            "so the held-out value has not left the conditioning set and the two "
            "rows are not independent held-out units. Compare per-outcome scores only "
            "when both models score the same observations with the same conditioning "
            "information. " + scale_sentences
        )
        if has_administration_row:
            print(
                f"The **{ADMINISTRATION_LABEL}** row is the one that can be: it "
                "sums every likelihood factor belonging to one administration "
                "into a single held-out case, so a paired administration is one "
                "observation with one importance weight rather than two, and "
                "nothing of the held-out row remains in the conditioning set. "
                "Repeated administrations of the same child are still separate "
                "cases, so it scores prediction of another administration like "
                "those in the frame — not generalisation to a new child, which "
                "is what grouped leave-one-subject-out answers. It is the row to "
                "read as this model's predictive accuracy, and the one to compare "
                "against another model of the same administrations.\n"
            )
        else:
            print(
                "This summary has **no administration-level row**. It reports only the "
                "conditional outcome scores.\n"
            )
        if {"psi", "conc"} <= parameters:
            # The joint sign/speech engine is the only one that adds
            # Dirichlet-Multinomial composition terms, and `psi` (the Plackett
            # odds ratio) with `conc` (the composition concentration) is the
            # pair only it samples, so their presence identifies the model
            # without the report cell having to be told which model it is in.
            composition = (
                "Two further likelihood terms — the within-understood four-cell "
                "composition and the within-produced three-cell composition — are "
                "excluded from every **per-outcome** row above, because a "
                "Dirichlet-Multinomial over cells is not the per-observation "
                "Beta-Binomial the other terms are. Those are precisely the terms "
                "that identify the sign–speech association $\\psi$."
            )
            if has_administration_row:
                print(
                    composition
                    + " They **are** included in the administration row, which is "
                    "why that row is the only one that scores $\\psi$ at all: a "
                    "cross-tabulation row's composition factor is summed into the "
                    "same held-out case as its words-understood factor, rather "
                    "than left in the conditioning set.\n"
                )
            else:
                print(
                    composition
                    + " **$\\psi$ is therefore not scored by leave-one-out at all** in "
                    "this fit. A cross-tabulation row does still contribute its "
                    "words-understood term, so the words-understood row holds out "
                    "one of that row's two factors while leaving its composition "
                    "factor in the conditioning set.\n"
                )

    display = table.copy()
    for column in ("elpd_loo", "se", "p_loo", "good_k_threshold"):
        if column in display:
            display[column] = display[column].astype(float).round(2)
    print(display.to_markdown(index=False))
    print()

    # The estimate is not usable without its reliability diagnostic, so the
    # verdict is printed rather than left for the reader to derive.
    total = int(table["n_data_points"].sum())
    very_bad = int(table["pareto_k_very_bad"].fillna(0).sum())
    if "pareto_k_unusable" in table and table["pareto_k_unusable"].notna().all():
        unusable = int(table["pareto_k_unusable"].sum())
    elif table["pareto_k_good"].notna().all():
        # Older writers counted only finite values in the good band. Its
        # complement includes missing values, unlike bad + very_bad.
        unusable = total - int(table["pareto_k_good"].sum())
    else:
        unusable = None
    print(
        "The Pareto $k$ counts say whether that estimate can be trusted. "
        "Leave-one-out here is approximated by importance sampling rather than "
        "by refitting the model without each observation in turn, and the "
        "approximation degrades for observations the model finds surprising. "
        "Counts are against the threshold in the table, which ArviZ sets from "
        "the sample size.\n"
    )
    if unusable is None or total == 0:
        print("The Pareto $k$ counts are unavailable or empty; reliability cannot be assessed.")
    elif unusable == 0:
        print(
            f"For this fit **every one of the {total:,} observations is within "
            "the threshold**, so the estimate above is reliable."
        )
    else:
        share = unusable / total
        print(
            f"For this fit **{unusable} of {total:,} observations "
            f"({share:.0%}) have non-finite Pareto $k$ or exceed the threshold** "
            f"({very_bad} finite values above 1), "
            "so the estimate above should be treated as indicative rather than "
            "as a precise quantity."
        )
        # Why, rather than only that. A high share here is the expected
        # signature of leaving out one *observation* from a model carrying
        # per-child effects, not evidence that the model fits badly -- and the
        # distinction decides what the reader should do about it.
        if parameters & {
            "tau_subject",
            "tau_subj_u",
            "tau_subj_q",
            "tau_subj_sign",
        }:
            print()
            print(
                "High Pareto k diagnoses an unreliable importance-sampling approximation; "
                "it does not by itself invalidate the prediction question or establish model misfit. "
                "Removing an observation can change a child's estimated effect substantially. "
                "Exact refits or a suitable alternative are needed to assess the same holdout. "
                "Holding all of a child's rows out instead asks about a new child. Choose the "
                "holdout unit from the intended use; child effects alone do not decide it. "
                + _held_out_check_sentence(read_manifest(directory))
            )

    dropped = int(
        table.get("n_dropped_degenerate", pd.Series(dtype=int)).fillna(0).sum()
    )
    if dropped:
        print()
        print(
            f"The scores exclude {dropped} pointwise contributions across the table. "
            "The same administration can contribute to more than one score. "
            "Check that the retained observations match before comparing models."
        )


# ---------------------------------------------------------------------------
# Sensitivity and recovery comparisons
# ---------------------------------------------------------------------------

#: Where a page finds the comparison outputs, relative to its fit directory.
_COMPARISON_ROOTS = ("../../comparisons", "comparisons", "../comparisons")


def _read_comparison(directory: str, name: str):
    """A comparison table by its path under ``comparisons/``, or ``None``."""
    for root in _COMPARISON_ROOTS:
        table = _read(os.path.join(directory, root), name)
        if table is not None:
            return table
    return None


def _markdown_cell(value) -> str:
    """One table cell; a pipe in a verdict would otherwise split its column."""
    if isinstance(value, float):
        if math.isnan(value):
            return "—"
        whole = value.is_integer() or abs(value) >= 100
        return f"{value:,.0f}" if whole else f"{value:.3g}"
    return "—" if value is None else str(value).replace("|", "\\|")


def _print_table(table, columns: list[str]) -> None:
    """Print the named columns that ``table`` has, in the order given."""
    shown = [column for column in columns if column in table.columns]
    rows = [
        [_markdown_cell(value) for value in values]
        for values in table[shown].itertuples(index=False, name=None)
    ]
    # Pandoc sizes the columns of a wide table from the lengths of these rules.
    rules = [
        "-" * max(len(column), min(max((len(row[i]) for row in rows), default=0), 40))
        for i, column in enumerate(shown)
    ]
    for row in (shown, rules, *rows):
        print("| " + " | ".join(row) + " |")
    print()


def render_robustness_matrix(model_id: str, *, directory: str = ".") -> None:
    """Print a model's sensitivity comparison and how to read its verdicts.

    Reads ``robustness_matrix_<model>.csv`` from ``scripts/compare_sensitivity.py``.
    The guidance follows the verdict rules in ``sensitivity.compare.summarise``.
    """
    print(
        "Sensitivity variants refit the model under changed assumptions. The table "
        "compares their reported quantities with this fit's 89% intervals and records "
        "missing or unsuitable comparisons. This is a screen for sensitivity to the "
        "tested choices, not proof that all assumptions are harmless."
    )
    print()
    matrix = _read_comparison(
        directory, f"sensitivity/robustness_matrix_{model_id.lower()}"
    )
    if matrix is None:
        print(
            "_The sensitivity comparison has not been computed into this output root, "
            "so no robustness matrix is available for this render._"
        )
        return
    _print_table(
        matrix,
        [
            "variant",
            "status",
            "n_within_ci",
            "n_checked",
            "max_abs_delta",
            "max_abs_delta_quantity",
            "quantities_outside_ci",
            "verdict",
            "baseline_fit_utc",
            "variant_fit_utc",
        ],
    )
    print(
        "Read the `verdict` column first. It asks whether each of a variant's estimates "
        "falls inside this fit's 89% interval. **Robust** means that every checked "
        "estimate did and that neither fit carries a sampling caveat. It does not "
        "establish equivalence or rule out smaller changes that matter for a particular "
        "use. **Sensitive** means that at least one checked estimate fell outside, so what "
        "this page says about the quantities it names depends on that assumption. When "
        "every estimate stayed inside but either fit carries a sampling caveat, the "
        "verdict says so and does not call the variant robust. `n_within_ci` counts how "
        "many of the `n_checked` estimates fell inside. `max_abs_delta` is the largest "
        "change in any estimate, in that quantity's own units."
    )
    print()
    print(
        "A row that was not assessed is not evidence either way, and its `status` gives "
        "the reason. The variant may not have been fitted, may have failed its "
        "convergence gate, may not be a verified match for this fit, or may lack some of "
        "the quantities or ages this fit reports (`partial-coverage`). A `stale-baseline` "
        "row was scored against an earlier fit of this model, dated in "
        "`baseline_fit_utc`. Recompute it before reading its verdict beside the others."
    )


def render_recovery_matrix(
    model_id: str, *, quantities: tuple[str, ...] = (), directory: str = "."
) -> None:
    """Print a model's parameter-recovery scores, and any ``quantities`` in detail.

    Reads ``recovery_matrix_<model>.csv`` from ``scripts/fit_recovery.py``. The detail
    table follows the replicates that matrix scored, so a file an earlier run left
    beside it is never shown as a current result.
    """
    print(
        "Parameter recovery simulates a dataset from the model at a known parameter "
        "draw, refits the model to it through the same pipeline, and asks whether the "
        "posterior covers the truth it was generated from. A replicate is assessed only "
        "if its own fit's convergence is confirmed. A handful of replicates is indicative "
        "only: it can reveal a gross problem, and it cannot certify that the posterior is "
        "calibrated."
    )
    print()
    key = model_id.lower()
    matrix = _read_comparison(directory, f"recovery/recovery_matrix_{key}")
    if matrix is None:
        print("_No parameter-recovery comparison is available in this output root._")
        return
    _print_table(
        matrix,
        [
            "replicate",
            "truth_source",
            "converged",
            "n_targets",
            "n_within_ci89",
            "coverage_ci89",
            "coverage_ci50",
            "max_abs_z",
            "worst_quantity",
            "verdict",
        ],
    )
    print(
        "The pooled row counts correlated targets from the assessed replicates, so its "
        "coverage is descriptive and does not estimate long-run interval coverage."
    )
    if not quantities:
        return

    names = ", ".join(f"`{name}`" for name in quantities)
    details = []
    for row in matrix.itertuples(index=False):
        if not re.fullmatch(r"r\d+", str(row.replicate)):
            continue
        detail = _read_comparison(directory, f"recovery/recovery_{key}_{row.replicate}")
        if detail is None or "quantity" not in detail.columns:
            continue
        details.append(
            detail[detail["quantity"].isin(quantities)].assign(
                replicate=row.replicate, converged=getattr(row, "converged", None)
            )
        )
    details = [detail for detail in details if not detail.empty]
    print()
    if not details:
        print(f"_No per-replicate results for {names} are available beside this matrix._")
        return
    import pandas as pd

    print(
        f"The next table shows {names} in each replicate. A replicate that did not "
        "converge is listed, but its coverage is not evidence either way."
    )
    print()
    _print_table(
        pd.concat(details, ignore_index=True),
        [
            "replicate",
            "converged",
            "quantity",
            "truth",
            "posterior_median",
            "ci_lo",
            "ci_hi",
            "within_ci89",
            "z",
        ],
    )


# ---------------------------------------------------------------------------
# Named parameters
# ---------------------------------------------------------------------------


def render_parameter_rows(
    parameters: Mapping[str, str], *, heading: str = "Quantity", directory: str = "."
) -> None:
    """Print the recorded summary of each named parameter this fit has.

    ``parameters`` maps a ``diagnostics.csv`` name to its label.
    """
    table = _read_diagnostics(directory)
    present = [] if table is None else [name for name in parameters if name in table.index]
    if not present:
        names = ", ".join(f"`{name}`" for name in parameters)
        print(f"_This fit's `diagnostics.csv` has no row for {names}._")
        return
    print(f"| {heading} | Posterior mean | SD | 89% ETI | ESS (bulk) | R-hat |")
    print("| --- | ---: | ---: | --- | ---: | ---: |")
    for name in present:
        row = table.loc[name]
        print(
            f"| {parameters[name]} (`{name}`) | {row['mean']:.3f} | {row['sd']:.3f} | "
            f"{row['eti89_lb']:.3f} to {row['eti89_ub']:.3f} | "
            f"{row['ess_bulk']:,.0f} | {row['r_hat']:.3f} |"
        )
    print()


def interval_side(parameter: str, *, directory: str = ".") -> str | None:
    """Where a parameter's 89% interval lies: ``above``, ``below`` or ``spans`` zero.

    ``None`` when the fit has no such parameter.
    """
    table = _read_diagnostics(directory)
    if table is None or parameter not in table.index:
        return None
    row = table.loc[parameter]
    if row["eti89_lb"] > 0:
        return "above"
    return "below" if row["eti89_ub"] < 0 else "spans"


def render_child_correlation(independent: str, *, directory: str = ".") -> None:
    """Print ``rho_uq`` and state where its interval lies.

    ``independent`` names the model or models that fix the correlation at zero.
    """
    render_parameter_rows(
        {"rho_uq": "Correlation between child effects $\\rho_{uq}$"}, directory=directory
    )
    side = interval_side("rho_uq", directory=directory)
    if side is None:
        return
    reading = {
        "above": "lies entirely **above** zero. In this model, children who understand "
        "more than expected for their age also tend to say a larger share of what they "
        "understand",
        "below": "lies entirely **below** zero. In this model, children who understand "
        "more than expected for their age tend to say a smaller share of what they "
        "understand. Earlier fits pointed the other way, so investigate this before "
        "reporting it",
        "spans": "**spans** zero, so this fit does not distinguish the correlation from "
        f"the independence that {independent} assumes",
    }[side]
    print(f": Read from this fit's `diagnostics.csv`. The 89% equal-tailed interval {reading}.")


# ---------------------------------------------------------------------------
# Reader-facing blocks
# ---------------------------------------------------------------------------

#: How a report describes its own role. Owner decisions live in
#: `docs/models/README.md`; a template passes the role it already states.
READING_ROLES = frozenset({"record", "reference", "candidate", "development", "superseded"})


def _has_child_effects(present: set[str]) -> bool:
    return any(
        name in present
        for name in ("tau_subject", "tau_subj_u", "tau_subj_q", "tau_subj_sign", "tau_subj_u_0")
    ) or "subject_variance_share" in present


def render_reading_routes(
    role: str,
    *,
    instead: str | None = None,
    joint: bool = False,
    signing: bool = False,
    robustness: bool = False,
    recovery: bool = False,
    loo: bool = True,
) -> None:
    """Route families, practitioners and researchers through a standalone report.

    ``role`` is the page's stated reporting role. Development, candidate and
    superseded pages direct families and practitioners to ``instead`` or the
    model of record in the inventory.
    """
    if role not in READING_ROLES:
        raise ValueError(f"unknown reading role {role!r}; expected one of {sorted(READING_ROLES)}")

    print('::: {.callout-tip title="Three ways to read this page"}')
    print()
    if role in {"development", "candidate", "superseded"}:
        what = {
            "development": "a development step",
            "candidate": "a candidate that is not yet a model of record",
            "superseded": "a superseded model",
        }[role]
        target = f" **{instead}**" if instead else " the model of record named in the inventory"
        print(
            f"This page describes {what}. It is written for **researchers** following how the "
            f"model family was built. **Families and practitioners** should read{target} instead: "
            "nothing on this page is a reported number, and its own callouts say so."
        )
        print()
        print(":::")
        return

    reference = role == "reference"
    if reference:
        print(
            "**Families.** This is a typically-developing *reference* curve — a comparison "
            "scale for the Down syndrome pages, not a target any child should meet. If you "
            "are here from one of those pages, the [expectations table](#sec-predictions) "
            "shows the same quantities on the same scale; the note "
            "[Reading this page for one child](#sec-one-child) says what the ranges mean."
        )
    else:
        print(
            "**Families.** Start with the [expectations tables](#sec-predictions): expected "
            "words at each age, and the range a single child might fall in. Then read "
            "[Reading this page for one child](#sec-one-child), which says what those "
            "ranges do and do not mean for the child you know. Everything else on this "
            "page is how the numbers were made."
        )
    print()
    practitioner = [
        "**Practitioners.** The [expectations tables](#sec-predictions) carry the "
        "single-child ranges and the probability of scoring at or below common "
        "thresholds"
    ]
    if joint:
        practitioner.append(
            "; [Receptive to expressive](#sec-spoken-given-understood) maps a child's "
            "words understood to the words spoken the model expects"
        )
    if signing:
        practitioner.append(
            "; [What signing is worth to the child](#what-signing-is-worth-to-the-child) gives the "
            "sign-only vocabulary and what counting sign adds"
        )
    practitioner.append(
        ". The [monthly tables](#sec-monthly) show, in their `n_obs` column, where the "
        "evidence runs out."
    )
    print("".join(practitioner))
    print()
    researcher = [
        "**Researchers.** [Priors](#sec-priors) (the table is read from the fit's manifest), "
        "[Diagnostics](#sec-diagnostics) with the rendered verdict and the prior-to-posterior "
        "contraction table"
    ]
    if loo:
        researcher.append(", [Out-of-sample prediction](#sec-loo)")
    if robustness:
        researcher.append(", [Robustness](#sec-robustness)")
    if recovery:
        researcher.append(" and parameter recovery")
    researcher.append(", then [Limits](#sec-limits).")
    print("".join(researcher))
    print()
    print(":::")


def render_family_notes(directory: str = ".") -> None:
    """Explain checklist counts, predictive ranges and the sample's scope.
    """
    manifest = read_manifest(directory)
    definition = (manifest.get("model") or {}).get("definition") or {}
    population = definition.get("population")
    n_trials = definition.get("n_trials")
    present = fitted_parameters(directory)
    child = _has_child_effects(present)

    inventory = f"the {n_trials:,}-word reference inventory" if n_trials else "a common reference inventory"
    # An id on a callout is read by Quarto as a cross-reference and must carry
    # one of its own prefixes (`nte-`, `wrn-`, ...); anything else is a fatal
    # filter error. The anchor the reading routes link to therefore goes on a
    # plain wrapping div, and the callout inside it stays unlabelled.
    print("::: {#sec-one-child}")
    print('::: {.callout-note title="Reading this page for one child"}')
    print()
    print(
        f"**What a count is.** Every number here is a parent- or carer-reported checklist "
        f"count, placed on {inventory} so that different studies' checklists can be "
        "compared. Some children completed the full reference checklist; other "
        "studies used shorter forms on the same scale."
    )
    print()
    if child:
        print(
            "**What the spread means.** Two kinds of range appear below. The narrower one is "
            "uncertainty about the *typical* child's curve. The wider one — the single-child "
            "range — is where individual children actually fall, and it is the one to read for "
            "a child you know. Children of the same age differ from one another far more than "
            "the average curve moves between ages, so a child outside the inner range is not "
            "unusual, and a child outside the outer range is uncommon rather than wrong."
        )
    else:
        print(
            "**What the spread means.** The ranges below describe where one more checklist "
            "from this pooled sample might fall. This model does not separate differences "
            "between children from differences between studies or between visits, so read "
            "the width as the spread of administrations, not as a clean statement about "
            "how much children differ."
        )
    print()
    if population == "td":
        print(
            "**Nobody is being ranked.** This is a typically-developing *reference*, not a "
            "target — what a different population did. It is not a norm any child is "
            "expected to meet and not a goal for an individual child; a gap between the two "
            "curves is a description, not a deficit to be closed on a timetable."
        )
    else:
        print(
            "**Nobody is being ranked.** These curves describe a pooled research sample of "
            "children with Down syndrome from several countries and studies — not the "
            "population, and not a norm. A child below the curve is not behind a standard; "
            "a child above it is not ahead of one. The curves say what these children did, "
            "with the range that came with it."
        )
    print()
    print(":::")
    print(":::")


def _first_present(columns, candidates):
    for candidate in candidates:
        if candidate in columns:
            return candidate
    return None


def render_expectations_table(
    outcome: str | None = None,
    *,
    directory: str = ".",
    thresholds: tuple[int, ...] = (0, 10, 50),
) -> None:
    """Print expected counts, available ranges, threshold probabilities and support.

    ``outcome`` is ``None`` for a single outcome or ``u``, ``s`` or ``sign``.
    Resolve columns by name and omit unavailable quantities. Predictive count
    intervals take precedence; expected-count intervals are the disclosed
    fallback. Nearby observation counts come from the monthly table.
    """
    suffix = "" if outcome is None else f"_{outcome}"
    summary = _read(directory, f"posterior_summary{suffix}")
    if summary is None or "age_months" not in summary.columns:
        print(
            f"_No `posterior_summary{suffix}.csv` for this fit, so the expectations table "
            "cannot be shown._"
        )
        return
    monthly = _read(directory, f"posterior_summary_monthly{suffix}")
    columns = list(summary.columns)
    label = _OUTCOME_LABELS.get(outcome, "words")

    expected = _first_present(
        columns, ["Ey_population_median", f"Ey{suffix}_median", "Ey_median"]
    )
    population = expected == "Ey_population_median"
    inner = (_first_present(columns, ["Y_ci50_lo"]), _first_present(columns, ["Y_ci50_hi"]))
    outer = (_first_present(columns, ["Y_ci_lo"]), _first_present(columns, ["Y_ci_hi"]))
    predictive = all(inner) and all(outer)
    if not predictive:
        # The joint modality engine writes no predictive count columns for its
        # per-outcome tables; fall back to the expected-count interval and say so.
        inner = (
            _first_present(columns, [f"Ey{suffix}_ci50_lo", "Ey_ci50_lo"]),
            _first_present(columns, [f"Ey{suffix}_ci50_hi", "Ey_ci50_hi"]),
        )
        outer = (
            _first_present(columns, [f"Ey{suffix}_ci_lo", "Ey_ci_lo"]),
            _first_present(columns, [f"Ey{suffix}_ci_hi", "Ey_ci_hi"]),
        )
    threshold_columns = []
    for k in thresholds:
        name = "P(Y=0)" if k == 0 else f"P(Y<={k})"
        if name in columns:
            threshold_columns.append((k, name))

    n_obs_by_age: dict[int, int] = {}
    last_observed = None
    if monthly is not None and {"age_months", "n_obs"} <= set(monthly.columns):
        for age, n in zip(monthly["age_months"], monthly["n_obs"], strict=True):
            try:
                n_obs_by_age[int(round(float(age)))] = int(n)
            except (TypeError, ValueError):
                continue
        observed = [a for a, n in n_obs_by_age.items() if n > 0]
        last_observed = max(observed) if observed else None

    header = ["Age (months)", f"Expected {label}"]
    if all(inner):
        header.append("50% predictive interval" if predictive else "50% interval")
    if all(outer):
        header.append("89% predictive interval" if predictive else "89% interval")
    for k, _ in threshold_columns:
        header.append("P(no words)" if k == 0 else f"P(≤{k} words)")
    if n_obs_by_age:
        header.append("Observations nearby")

    print("| " + " | ".join(header) + " |")
    print("|" + " ---: |" * len(header))
    beyond = False
    for _, row in summary.iterrows():
        try:
            age = int(round(float(row["age_months"])))
        except (TypeError, ValueError):
            continue
        n_here = n_obs_by_age.get(age)
        extrapolated = last_observed is not None and age > last_observed
        beyond = beyond or extrapolated
        cells = [f"{age}†" if extrapolated else f"{age}"]
        cells.append(f"{float(row[expected]):.0f}" if expected else "—")
        if all(inner):
            cells.append(f"{float(row[inner[0]]):.0f}–{float(row[inner[1]]):.0f}")
        if all(outer):
            cells.append(f"{float(row[outer[0]]):.0f}–{float(row[outer[1]]):.0f}")
        for _, name in threshold_columns:
            cells.append(f"{100 * float(row[name]):.0f}%")
        if n_obs_by_age:
            cells.append("—" if n_here is None else f"{n_here:,}")
        print("| " + " | ".join(cells) + " |")
    print()

    caption = [": "]
    if population:
        caption.append(
            f"Expected {label} is the posterior median of the reference curve, "
            "with study and child effects set to zero. "
        )
    else:
        caption.append(f"Expected {label} is the median of the fitted trajectory. ")
    if predictive:
        caption.append(
            "The predictive intervals describe possible scores on one assessment "
            "under the model's prediction conditions. They include uncertainty in "
            "the fitted curve and variation in observed counts. "
        )
    elif all(outer):
        caption.append(
            "The intervals describe uncertainty in the expected count. "
            "This table has no predictive intervals for an individual assessment. "
        )
    if threshold_columns:
        caption.append(
            "Threshold columns give the probability that a single child scores at or below "
            "that count. "
        )
    if n_obs_by_age:
        caption.append(
            "*Observations nearby* is the number of administrations within the monthly "
            "window around that age, read from the monthly table — the honest guide to where "
            "these expectations rest on data. "
        )
    if beyond and last_observed is not None:
        caption.append(
            f"† Ages above {last_observed} months lie beyond the last observation for this "
            "outcome: those rows are the model extrapolating, not evidence."
        )
    print("".join(caption).rstrip())


def render_diagnostic_verdict(directory: str = ".") -> None:
    """Render the recorded diagnostic thresholds, observed extremes and gate status.

    Reads ``diagnostics_summary.json`` and sampling parameters from the manifest.
    Uses ``diagnostics.csv`` to name an extreme only when its value matches the
    gate's recorded extreme; otherwise identifies it as an unlisted element.
    """
    # The strict shared JSON reader is safe for this file specifically: the
    # shared diagnostics writer sanitises non-finite values before writing it,
    # so a bare NaN or Infinity token here would itself be the defect. The fit
    # manifest is deliberately *not* read this way -- see `read_manifest`.
    read = read_json(os.path.join(directory, "diagnostics_summary.json"))
    if read.status == "missing":
        print(
            "_No `diagnostics_summary.json` for this fit, so the gate verdict cannot be shown._"
        )
        return
    if read.status == "invalid" or not isinstance(read.value, dict):
        print(
            "_The diagnostics summary for this fit could not be read "
            f"(`{read.reason or 'not a JSON object'}`), so the gate verdict "
            "cannot be shown._"
        )
        return
    summary = read.value

    thresholds = summary.get("thresholds") or {}
    rhat_max = thresholds.get("rhat_max", 1.01)
    ess_min = thresholds.get("ess_threshold", 400)
    bfmi_min = thresholds.get("bfmi_threshold", 0.3)
    checks = summary.get("checks") or {}

    max_rhat = summary.get("max_rhat")
    min_ess = summary.get("min_ess")

    # The gate also screens random-effect elements omitted from the table.
    # Name a listed entry only when its value matches the gate's extreme.
    unlisted = "an element the table does not list"
    worst_rhat_name = best_ess_name = None
    table = _read(directory, "diagnostics")
    if table is not None:
        import pandas as pd

        try:
            named = pd.read_csv(os.path.join(directory, "diagnostics.csv"), index_col=0)
            if "r_hat" in named.columns and max_rhat is not None:
                column = named["r_hat"].astype(float)
                worst_rhat_name = (
                    str(column.idxmax())
                    if abs(float(column.max()) - float(max_rhat)) <= 5e-4
                    else unlisted
                )
            ess_columns = [c for c in ("ess_bulk", "ess_tail") if c in named.columns]
            if ess_columns and min_ess is not None:
                stacked = named[ess_columns].astype(float)
                table_min = float(stacked.min().min())
                if abs(table_min - float(min_ess)) <= 0.01 * max(float(min_ess), 1.0):
                    best_ess_name = str(stacked.stack().idxmin()[0])
                else:
                    best_ess_name = unlisted
        except OSError, ValueError, TypeError, IndexError:
            pass

    divergences = summary.get("divergences")
    bfmi = summary.get("bfmi_per_chain") or []
    finite_bfmi = [
        value for value in bfmi if value is not None and math.isfinite(value)
    ]
    min_bfmi = min(finite_bfmi) if len(finite_bfmi) == len(bfmi) and bfmi else None

    def mark(ok):
        return "pass" if ok else "**fail**"

    print("| Check | This fit | Threshold | Tier | Result |")
    print("| --- | --- | --- | --- | --- |")
    if max_rhat is not None:
        where = (
            f" ({worst_rhat_name})"
            if worst_rhat_name == unlisted
            else f" (`{worst_rhat_name}`)"
            if worst_rhat_name
            else ""
        )
        print(
            f"| Largest R-hat | {max_rhat:.6f}{where} | ≤ {rhat_max:g} | hard | "
            f"{mark(checks.get('rhat', True) and max_rhat <= rhat_max)} |"
        )
    else:
        print(f"| Largest R-hat | unavailable | ≤ {rhat_max:g} | hard | unknown |")
    if min_ess is not None:
        where = (
            f" ({best_ess_name})"
            if best_ess_name == unlisted
            else f" (`{best_ess_name}`)"
            if best_ess_name
            else ""
        )
        print(
            f"| Smallest effective sample size | {min_ess:,.0f}{where} | ≥ {ess_min:,} | hard | "
            f"{mark(checks.get('ess', True) and min_ess >= ess_min)} |"
        )
    else:
        print(
            f"| Smallest effective sample size | unavailable | ≥ {ess_min:,} | hard | unknown |"
        )
    if divergences is not None:
        print(
            f"| Divergent transitions | {divergences:,} | 0 | soft | "
            f"{mark(checks.get('divergences', divergences == 0))} |"
        )
    if min_bfmi is not None:
        print(
            f"| Smallest energy BFMI across chains | {min_bfmi:.3f} | ≥ {bfmi_min:g} | soft | "
            f"{mark(checks.get('bfmi', min_bfmi >= bfmi_min))} |"
        )
    else:
        print(
            f"| Smallest energy BFMI across chains | unavailable | ≥ {bfmi_min:g} | soft | **fail** |"
        )
    unassessable = summary.get("unassessable_parameters") or []
    if not diagnostics_scan_completed(summary):
        scan = (
            "did not complete"
            if summary.get("scan_completed") is False
            else "unavailable"
        )
        result = "**fail**" if summary.get("scan_completed") is False else "unknown"
        print(f"| R-hat/ESS scan | {scan} | completed | hard | {result} |")
    if not diagnostics_assessable(summary):
        detail = ", ".join(unassessable) if unassessable else "unavailable diagnostics"
        result = (
            "**fail**"
            if unassessable or checks.get("diagnostics_assessable") is False
            else "unknown"
        )
        print(
            f"| Parameters the gate could not assess | {detail} | none | hard | {result} |"
        )
    print()

    manifest = read_manifest(directory)
    params = (manifest.get("sampling") or {}).get("parameters") or {}
    effort = []
    if params.get("chains") and params.get("draws"):
        effort.append(f"{params['chains']:,} chains × {params['draws']:,} draws")
    if params.get("tune"):
        effort.append(f"after {params['tune']:,} tuning draws")
    if params.get("target_accept"):
        effort.append(f"at target acceptance {params['target_accept']:g}")
    hard_status = hard_tier_status(summary)
    hard = hard_status is HardConvergenceStatus.PASSED
    soft = (
        divergences is not None
        and divergences == 0
        and min_bfmi is not None
        and min_bfmi >= bfmi_min
        and bool(checks.get("divergences", True))
        and bool(checks.get("bfmi", True))
    )
    if hard and soft:
        verdict = "This fit clears both tiers of the convergence gate."
    elif hard:
        verdict = (
            "This fit clears the **hard** tier (R-hat and effective sample size) but not the "
            "**soft** tier; the caveat block above says what was recorded and the reported "
            "intervals should be read with that in mind."
        )
    elif hard_status is HardConvergenceStatus.UNKNOWN:
        verdict = (
            "The hard convergence tier **cannot be assessed** from the recorded "
            "diagnostics. These results are provisional and must not be published "
            "as a completed fit."
        )
    else:
        verdict = "This fit **does not clear the hard tier**."
        if summary.get("accepted_rhat_exception"):
            verdict += " The caveat block above states the recorded exception."
        else:
            verdict += " These results are provisional and must not be published as a completed fit."
    sentence = verdict
    if effort:
        sentence += " Sampled with " + ", ".join(effort) + "."
    print(
        ": " + sentence + " Read from `diagnostics_summary.json` and the fit manifest."
    )


#: Contraction at or below which a report says a parameter's spread changed little.
#: Equal to ``CONTRACTION_FLOOR`` in ``scripts/prior_vs_posterior.py``, which flags
#: the same parameters on the console.
_LITTLE_CONTRACTION = 0.05


def render_prior_posterior_contraction(directory: str = ".") -> None:
    """Render stored changes in marginal spread and prior-tail location.

    ``scripts/prior_vs_posterior.py --table`` writes contraction as
    ``1 - posterior SD / prior SD`` and the prior CDF at the posterior mean.
    Neither summary proves that a prior binds or that the data provided no
    information. Missing tables get an explicit instruction to generate them.
    """
    table = _read(directory, "prior_posterior_contraction")
    if table is None:
        print(
            "_No prior-to-posterior contraction table for this fit "
            "(`prior_posterior_contraction.csv` absent — run "
            "`scripts/prior_vs_posterior.py --table` against the fitted output to produce it)._"
        )
        return
    needed = {"parameter", "posterior_mean", "posterior_sd", "prior_cdf", "contraction"}
    if not needed <= set(table.columns):
        print("_The contraction table for this fit does not carry the expected columns._")
        return

    descriptions = {parameter: description for parameter, description, _, _ in _PRIOR_SPECS}
    has_prior = {"prior_median", "prior_sd"} <= set(table.columns)
    rows = table.sort_values("contraction").itertuples(index=False)

    header = ["Parameter", "Prior median", "Prior SD"] if has_prior else ["Parameter"]
    header += ["Posterior mean", "Posterior SD", "Contraction", "Prior CDF at the mean", "Reading"]
    print("| " + " | ".join(header) + " |")
    print("| --- |" + " ---: |" * (len(header) - 2) + " --- |")
    prior_driven = []
    pressing = []
    for row in rows:
        name = str(row.parameter)
        label = descriptions.get(name, f"`{name}`")
        contraction = float(row.contraction)
        cdf = float(row.prior_cdf)
        if contraction <= _LITTLE_CONTRACTION:
            reading = "little reduction in spread"
            prior_driven.append(name)
        elif cdf >= 0.95 or cdf <= 0.05:
            reading = "posterior mean in a prior tail"
            pressing.append(name)
        else:
            reading = "posterior spread reduced"
        cells = [label]
        if has_prior:
            cells += [f"{float(row.prior_median):.3g}", f"{float(row.prior_sd):.3g}"]
        cells += [
            f"{float(row.posterior_mean):.3g}",
            f"{float(row.posterior_sd):.3g}",
            f"{contraction:.2f}",
            f"{cdf:.2f}",
            reading,
        ]
        print("| " + " | ".join(cells) + " |")
    print()
    summary = (
        ": Contraction is 1 minus posterior SD / prior SD. A value of 1 means zero posterior SD, "
        "0 means the posterior is no narrower than the prior, and a value at or below "
        f"{_LITTLE_CONTRACTION:g} is marked as little reduction in spread. This statistic does not measure changes "
        "in location or shape and cannot establish that the data taught us nothing. "
        "The prior CDF locates the posterior mean within the prior. A tail value "
        "is a reason to inspect prior sensitivity, not proof of a binding boundary. Computed by "
        "`scripts/prior_vs_posterior.py`."
    )
    if prior_driven:
        summary += (
            f" Little reduction in spread here: {', '.join(f'`{n}`' for n in prior_driven)}."
        )
    if pressing:
        summary += f" Posterior means in prior tails: {', '.join(f'`{n}`' for n in pressing)}."
    print(summary)


def _print_age_band_coverage(detail) -> None:
    """The administrations carrying each outcome, by age band, from a rebuilt frame."""
    outcomes = [c for c in ("understood", "spoken", "signed") if c in detail.columns]
    if not outcomes or "age" not in detail.columns:
        return
    bands = [(0, 24), (24, 48), (48, 72), (72, 96), (96, 1000)]
    print()
    print("| Age band (months) | " + " | ".join(outcomes) + " |")
    print("| --- |" + " ---: |" * len(outcomes))
    for lo, hi in bands:
        band = detail[(detail["age"] >= lo) & (detail["age"] < hi)]
        if band.empty:
            continue
        label = f"{lo}–{hi}" if hi < 1000 else f"{lo} and above"
        print(
            f"| {label} | "
            + " | ".join(f"{int(band[c].notna().sum()):,}" for c in outcomes)
            + " |"
        )
    print()
    print(
        ": Administrations carrying each outcome, by age band. The bands with few rows "
        "are where the curves rest on the model rather than on observations."
    )


def _verified_frame(manifest: dict):
    """Rebuild the registered model's frame and compare its recorded hash.

    Returns ``(frame, None)`` on a match, otherwise ``(None, reason)``. A matching
    hash checks rows, values and order. It does not verify the current likelihood
    or make a sensitivity arm equivalent to the registered definition.
    """
    data = manifest.get("data") or {}
    try:
        from vocab_growth.analysis_frames import (
            analysis_frame_hash,
            build_analysis_frame,
        )
        from vocab_growth.models.definitions import MODEL_REGISTRY

        model_id = str((manifest.get("model") or {}).get("model_id") or "").lower()
        recorded = data.get("analysis_frame_hash")
        registered = MODEL_REGISTRY.get(model_id)
        if registered is None or not recorded:
            return None, "the registered definition or the recorded frame hash is unavailable"
        frame, _ = build_analysis_frame(model_id, registered)
        if analysis_frame_hash(frame) != recorded:
            return None, "the frame the current loader rules build no longer hashes to the fitted one"
        return frame, None
    except Exception as exc:  # pragma: no cover - render robustness, not model logic
        return None, f"it could not be rebuilt here (`{type(exc).__name__}`)"


def render_frame_composition(directory: str = ".") -> None:
    """Describe administrations, children and outcomes from recorded data metadata.

    Per-study child counts and age spans use a rebuilt frame only when its hash
    matches the fit's recorded frame. Otherwise render available manifest totals
    and explain why details are unavailable. Repeat visits help distinguish
    persistent child differences from residual variation; their share alone
    does not establish identification.
    """
    manifest = read_manifest(directory)
    data = manifest.get("data") or {}
    rows = data.get("rows")
    children = data.get("children")
    counts = data.get("observed_outcome_counts") or {}
    per_study = data.get("source_row_counts") or {}
    if not rows and not per_study:
        print("_No fit manifest for this fit, so the frame composition cannot be read._")
        return

    facts = []
    if rows:
        facts.append(f"**{rows:,} administrations**")
    if children:
        facts.append(f"from **{children:,} children**")
        if rows:
            facts.append(f"({rows / children:.2f} administrations per child on average)")
    if counts:
        facts.append(
            "; outcome rows: " + ", ".join(f"{k} {v:,}" for k, v in counts.items())
        )
    print(" ".join(facts).replace(" ;", ";") + ".")
    print()

    detail, reason = _verified_frame(manifest)

    if detail is not None and "age" in detail.columns and "subject_id" not in detail.columns:
        # The engines without child effects build a frame with no child key --
        # which is a fact about the model, not a gap in the record: every row
        # enters the likelihood as an independent administration. The plain
        # bivariate frame carries no study key either; the trivariate one keeps
        # `study` for its signing-source masks. Say which, and give what the
        # frame does carry.
        if "study" in detail.columns:
            print("| Study | Administrations | Ages (months) |")
            print("| --- | ---: | --- |")
            for study, group in sorted(detail.groupby("study"), key=lambda kv: -len(kv[1])):
                print(f"| `{study}` | {len(group):,} | {group['age'].min():.0f}–{group['age'].max():.0f} |")
            print()
            print(
                ": Rebuilt from the current data through the same loader rules the fit used, and "
                "verified to hash to the frame this fit recorded. **This frame carries no child "
                "key**: the model treats every administration as independent, so the share of "
                "children seen more than once is not part of what it fitted, and the study "
                "column above labels rows without entering the likelihood."
            )
        else:
            print(
                ": Rebuilt from the current data through the same loader rules the fit used, and "
                "verified to hash to the frame this fit recorded. **This frame carries no study "
                "or child key**: the model treats every administration as independent, so "
                "neither a per-study breakdown nor the share of children seen more than once is "
                "part of what it fitted."
            )
        _print_age_band_coverage(detail)
        return

    if detail is not None and {"study", "subject_id"} <= set(detail.columns):
        by_study = detail.groupby("study")
        print("| Study | Administrations | Children | Ages (months) |")
        print("| --- | ---: | ---: | --- |")
        for study, group in sorted(by_study, key=lambda kv: -len(kv[1])):
            ages = group["age"] if "age" in group.columns else None
            span = f"{ages.min():.0f}–{ages.max():.0f}" if ages is not None else "—"
            print(
                f"| `{study}` | {len(group):,} | {group['subject_id'].nunique():,} | {span} |"
            )
        print()
        visits = detail.groupby("subject_id").size()
        repeaters = visits[visits > 1]
        repeat = float((visits > 1).mean()) if len(visits) else float("nan")
        typical = f" (median {repeaters.median():.0f} visits for those who were)" if len(repeaters) else ""
        print(
            f": Rebuilt from the current data through the same loader rules the fit used, and "
            f"verified to hash to the frame this fit recorded. "
            f"**{repeat:.0%} of children were seen more than once**{typical}; that share is "
            "what identifies persistent between-child differences separately from residual "
            "spread."
        )
        _print_age_band_coverage(detail)
    elif per_study:
        print("| Study | Administrations |")
        print("| --- | ---: |")
        for study, n in sorted(per_study.items(), key=lambda kv: -int(kv[1])):
            print(f"| `{study}` | {int(n):,} |")
        print()
        note = ": Rows per contributing study, as this fit's manifest records them."
        if reason:
            note += (
                f" Children and age spans per study are not shown because {reason}; "
                "the totals above are exact."
            )
        print(note)


#: Which sampled kappa parameter governs which part of a two-anchor curve. The
#: engines build ``kappa(age) = kappa_min + exp(a + b z)`` and give the age term
#: priors at two reference ages, so a flagged parameter implicates a *region* of
#: the curve rather than the whole of it -- which is the difference between "do
#: not read this figure" and "do not read this end of it".
_KAPPA_ROLE_REGIONS = {
    "min": "the floor the curve cannot fall below, at every age",
    "excess_young": "the curve at and below the younger reference age",
    "excess_old": "the curve at and above the older reference age",
    # The legacy intercept-and-slope form, still carried by VG05, VG07 and VG08
    # on both outcomes and by VG14 and VG15 on signing. Its parameters are named
    # `a_kappa_s` and `b_kappa_mag_s`, which do not begin with "kappa" -- the
    # first cut of this block matched on that prefix and silently dropped them,
    # so VG08's page reported one caveat and omitted the strongest prior-data
    # conflict in the suite.
    "level": "the height of the curve at the pool's mean age",
    "slope": "how steeply the curve falls with age",
}

#: Name prefix to role. Ordered longest-first so `kappa_min` is not read as
#: `kappa`.
_KAPPA_ROLE_PREFIXES = (
    ("kappa_excess_young", "excess_young"),
    ("kappa_excess_old", "excess_old"),
    ("kappa_min", "min"),
    ("b_kappa_mag", "slope"),
    ("a_kappa", "level"),
)


def _kappa_role_and_suffix(name: str):
    """Split a dispersion parameter name into ``(role, outcome suffix)``.

    Returns ``(None, None)`` for a name that is not a dispersion parameter.
    """
    if "kappa" not in name:
        return None, None
    for prefix, role in _KAPPA_ROLE_PREFIXES:
        if name.startswith(prefix):
            rest = name[len(prefix):]
            for candidate in ("_sign", "_u", "_s"):
                if rest == candidate:
                    return role, candidate.lstrip("_")
            return role, None
    return None, None


def _kappa_curve_scope(suffix, n_trials) -> str:
    """One sentence naming the denominator a kappa's dispersion is measured on."""
    if suffix == "u" or suffix is None:
        pool = f"the {n_trials:,}-item reference inventory" if n_trials else "the reference inventory"
        return f"counts out of {pool}"
    conditional = {"s": "spoken among the words that child understands",
                   "sign": "signed among the words that child understands"}[suffix]
    return (
        f"the **conditional** ratio — {conditional} — measured on that child's own "
        "understood count as the denominator"
    )


def render_dispersion_scope(directory: str = ".") -> None:
    """Describe each dispersion curve's denominator and available screening evidence.

    Comprehension uses the item pool; nested spoken and signed outcomes use the
    child's understood count. Concentrations depend on the model's mean and
    random-effect structure, so their levels need not be comparable. Read scope
    from the manifest, diagnostics and contraction table.
    """
    manifest = read_manifest(directory)
    definition = ((manifest.get("model") or {}).get("definition")) or {}
    n_trials = (manifest.get("data") or {}).get("n_trials") or definition.get("n_trials")
    suffixes = [
        suffix
        for suffix in (None, "u", "s", "sign")
        if _read(directory, "posterior_kappa" if suffix is None else f"posterior_kappa_{suffix}")
        is not None
    ]
    if not suffixes:
        print("_This fit writes no posterior dispersion curve, so there is no per-age scope to state._")
        return

    print("| Curve | What its dispersion is measured on |")
    print("| --- | --- |")
    for suffix in suffixes:
        name = "$\\kappa$" if suffix is None else f"$\\kappa_{{{suffix}}}$"
        print(f"| {name} ({_OUTCOME_LABELS[suffix]}) | {_kappa_curve_scope(suffix, n_trials)} |")
    print()

    if {"u", "s"} <= set(suffixes):
        count = {2: "two", 3: "three", 4: "four"}.get(len(suffixes), str(len(suffixes)))
        print(
            f": These {count} curves sit on **different denominators**: one marginal on the "
            "item pool, the rest conditional on each child's own understood count. Their "
            "concentrations alone cannot rank the variability of their counts. Count variance "
            "also depends on the denominator and the mean. The findings table reports "
            "variance inflation at the youngest and oldest reported ages. For each outcome, "
            "it calculates the factor at the fixed reference denominator."
        )
        print()

    _print_nested_outcome_split(manifest, directory)
    _print_kappa_identification(directory, definition, suffixes)

    print()
    print(
        "$\\kappa$ describes dispersion conditional on the model's mean curve and child "
        "effects. Changing that structure can change the fitted concentration, but adding "
        "child slopes does not guarantee a direction. Before comparing models, check their "
        "likelihoods, denominators and treatment of child variation. Predictive counts under "
        "the same conditions provide a comparison of total variability."
    )


def _print_nested_outcome_split(manifest: dict, directory: str) -> None:
    """Count spoken rows with usable understood denominators and fallback rows.

    Usable rows inform the nested ratio likelihood. The definition's fallback
    treatment governs the remaining rows. A matching rebuilt frame is required
    before reporting these counts.
    """
    from vocab_growth.models.likelihood_utils import SPOKEN_FALLBACK_PAIRED_ONLY

    treatment = ((manifest.get("model") or {}).get("definition") or {}).get("spoken_fallback")
    if not treatment:
        return
    frame, reason = _verified_frame(manifest)
    if frame is None or not {"understood", "spoken"} <= set(frame.columns):
        if reason:
            print(f"_The conditional/fallback split is not shown because {reason}._")
            print()
        return

    import pandas as pd

    understood = pd.to_numeric(frame["understood"], errors="coerce")
    spoken = pd.to_numeric(frame["spoken"], errors="coerce")
    has_spoken = spoken.notna()
    total = int(has_spoken.sum())
    if not total:
        return
    conditional = int((has_spoken & understood.notna() & (spoken <= understood)).sum())
    fallback = total - conditional
    share = fallback / total

    if not fallback:
        print(
            f"Every one of the {total:,} production rows carries a usable understood count, "
            f"so $\\kappa_s$ is the conditional ratio's dispersion throughout — the "
            f"`{treatment}` fallback is declared but never reached."
        )
        print()
        return

    if treatment == SPOKEN_FALLBACK_PAIRED_ONLY:
        print(
            f"Of the {total:,} production rows, **{conditional:,} ({1 - share:.0%})** carry "
            f"a usable understood count and enter the conditional likelihood. The remaining "
            f"**{fallback:,} ({share:.0%})** lack a usable denominator and are omitted from "
            "the spoken likelihood by `paired_only`. Any usable understood counts remain "
            "in the comprehension likelihood."
        )
        print()
        return

    print(
        f"Of the {total:,} production rows, **{conditional:,} ({1 - share:.0%})** carry a usable "
        f"understood count and enter as the conditional ratio; the remaining "
        f"**{fallback:,} ({share:.0%})** lack a usable denominator and enter through the `{treatment}` "
        "treatment. Depending on that treatment, the fallback concentration reuses "
        "$\\kappa_s$, multiplies it by a fitted factor, or derives it from the understood "
        "and ratio distributions by moment matching. The displayed $\\kappa_s$ is the "
        "conditional concentration; fallback rows can also inform its underlying parameters."
    )
    print()


def _print_kappa_identification(directory: str, definition: dict, suffixes: list) -> None:
    """Report per-parameter changes in spread and prior-tail location.

    Each flagged parameter gets its own descriptive bullet. These summaries
    cannot establish absent learning, a binding prior or parameter reliability.
    Even coupled intercept and slope parameters retain separate summaries.
    """
    table = _read(directory, "prior_posterior_contraction")
    if table is None or "flags" not in table.columns:
        return

    anchor_ages = {}
    for suffix in suffixes:
        field = "kappa" if suffix is None else f"kappa_{suffix}"
        block = definition.get(field)
        if isinstance(block, dict) and block.get("anchor_ages"):
            anchor_ages[suffix] = tuple(block["anchor_ages"])

    found = []
    for row in table.itertuples(index=False):
        name = str(row.parameter)
        role, suffix = _kappa_role_and_suffix(name)
        if role is None:
            continue
        contraction = float(row.contraction)
        cdf = float(row.prior_cdf)
        # Recompute the two-sided prior-tail screen rather than relying on
        # historical one-sided flags in the CSV.
        pressing = cdf >= 0.95 or cdf <= 0.05
        unestimated = contraction <= _LITTLE_CONTRACTION and not pressing
        if not (pressing or unestimated):
            continue
        region = _KAPPA_ROLE_REGIONS.get(role, "this curve")
        if suffix in anchor_ages and role in ("excess_young", "excess_old"):
            young, old = anchor_ages[suffix][0], anchor_ages[suffix][-1]
            age = young if role == "excess_young" else old
            region = (
                f"the curve at and {'below' if role == 'excess_young' else 'above'} "
                f"{age:.0f} months"
            )
        found.append(
            {"name": name, "role": role, "suffix": suffix, "region": region,
             "cdf": cdf, "contraction": contraction, "pressing": pressing}
        )

    notes = []
    for item in found:
        outcome = _OUTCOME_LABELS.get(item["suffix"], "words")
        if item["pressing"]:
            reading = "its posterior mean lies in a prior tail"
        else:
            reading = "its posterior spread is little reduced from its prior spread"
        notes.append(
            f"- **{item['region']}** for {outcome}: `{item['name']}` has contraction "
            f"{item['contraction']:.2f} and prior CDF at its posterior mean "
            f"{item['cdf']:.2f}; {reading}. These summaries do not establish a prior "
            "boundary, absence of learning, or the reliability of the curve. Inspect "
            "the full distributions and the prior sensitivity analysis."
        )

    if not notes:
        print(
            "No dispersion parameter meets these spread or prior-tail screening thresholds. "
            "That alone does not establish data support or robustness to the prior."
        )
        print()
        return

    print('::: {.callout-warning title="Dispersion parameters that moved little or sit in a prior tail"}')
    print()
    for note in notes:
        print(note)
    print()
    print(
        "Read from the fit's own prior-to-posterior contraction table, not asserted here."
    )
    print()
    print(":::")
    print()


#: Comprehension levels at which the by-understood curve is set beside the
#: children who actually understood that many words. Filtered at render time to
#: the range the curve covers.
_CONDITIONAL_PRODUCTION_LEVELS = (50, 100, 200, 300, 400, 500, 600)


def observed_production_ratio_at_levels(frame, levels, *, tolerance: float = 0.10):
    """Summarise observed spoken/understood ratios near each comprehension level.

    Include a level when at least ten administrations have usable spoken counts
    and understood counts within ``tolerance`` of it. Return administration
    counts, distinct ``subject_key`` counts where available, ratio median and
    quartiles, and median age where available. Repeated visits remain separate
    observations; these summaries mix the ages and studies in each window.
    """
    import pandas as pd

    understood = pd.to_numeric(frame["understood"], errors="coerce")
    spoken = pd.to_numeric(frame["spoken"], errors="coerce")
    ratio = spoken / understood
    rows = []
    for level in levels:
        window = (
            (understood >= (1 - tolerance) * level)
            & (understood <= (1 + tolerance) * level)
            & spoken.notna()
        )
        n = int(window.sum())
        if n < 10:
            continue
        observed = ratio[window]
        rows.append(
            {
                "level": float(level),
                "n": n,
                "children": int(frame.loc[window, "subject_key"].nunique())
                if "subject_key" in frame.columns
                else n,
                "median": float(observed.median()),
                "q25": float(observed.quantile(0.25)),
                "q75": float(observed.quantile(0.75)),
                "median_age": float(frame.loc[window, "age"].median())
                if "age" in frame.columns
                else float("nan"),
            }
        )
    return pd.DataFrame(rows, columns=["level", "n", "children", "median", "q25", "q75", "median_age"])


def render_conditional_production_check(directory: str = ".") -> None:
    """Compare the reference ratio curve with observed ratios near count levels.

    The reference curve pairs expected comprehension and its production ratio
    at the same age, with zero child and study effects. Observed ratios condition
    on reported comprehension and pool ages, studies and repeated visits. These
    are different quantities, with no fixed direction for their difference.
    Use observations only when the rebuilt frame matches the fit's recorded hash.
    """

    curve = _read(directory, "production_rate_by_understood")
    if curve is None or not {"words_understood", "q_median"} <= set(curve.columns):
        print("_This fit writes no by-understood production curve, so there is nothing to check it against._")
        return

    print(
        "**What the curve above is, and is not.** Its horizontal axis is age re-expressed "
        "as the reference child's expected comprehension (zero study and child effects), "
        "and its vertical axis is the population ratio at that same age. It describes how "
        "the two population trajectories move together as children get older. It is "
        "**not** the share of their comprehension that children who understand a given "
        "number of words actually speak: that quantity conditions on the child's own "
        "count, mixes every child who reached it at any age and every study that "
        "contributed one. Its difference from the reference curve depends on the "
        "selected ages, studies and child effects; no fixed direction follows "
        "from conditioning alone."
    )
    print()

    manifest = read_manifest(directory)
    frame, reason = _verified_frame(manifest)
    if frame is None or not {"understood", "spoken"} <= set(frame.columns):
        print(
            f"_The observed children are not shown beside the curve because "
            f"{reason or 'the frame carries no understood and spoken counts'}._"
        )
        return

    has_child = "subject_key" in frame.columns
    ages = frame["age"] if "age" in frame.columns else None
    x_max = float(curve["words_understood"].max())
    has_ci = {"ci_lo", "ci_hi"} <= set(curve.columns)
    observed_rows = observed_production_ratio_at_levels(
        frame, [lv for lv in _CONDITIONAL_PRODUCTION_LEVELS if lv <= x_max]
    ).set_index("level")

    header = ["Words understood", "Curve: population ratio"]
    if has_ci:
        header[-1] += " (89%)"
    header += ["Children observed near that level", "Their observed ratio, median (IQR)"]
    if ages is not None:
        header.append("Their median age")
    print("| " + " | ".join(header) + " |")
    print("| ---: | ---: | ---: | ---: |" + (" ---: |" if ages is not None else ""))

    shown = 0
    for level in _CONDITIONAL_PRODUCTION_LEVELS:
        if level > x_max or float(level) not in observed_rows.index:
            continue
        row = nearest_row(curve, key="words_understood", at=float(level))
        if row is None:
            continue
        seen = observed_rows.loc[float(level)]
        curve_cell = f"{float(row['q_median']):.2f}"
        if has_ci:
            curve_cell += f" [{float(row['ci_lo']):.2f}, {float(row['ci_hi']):.2f}]"
        who = f"{int(seen['children']):,} children" if has_child else f"{int(seen['n']):,} administrations"
        cells = [
            f"{level}",
            curve_cell,
            who,
            f"{seen['median']:.2f} ({seen['q25']:.2f}–{seen['q75']:.2f})",
        ]
        if ages is not None:
            cells.append(f"{seen['median_age']:.0f} months")
        print("| " + " | ".join(cells) + " |")
        shown += 1
    print()
    if not shown:
        print("_Too few observed children near any level the curve covers to set beside it._")
        return
    print(
        ": Observed children are those with a usable spoken count and an understood count "
        "within ±10% of the level, rebuilt from the current data through the loader rules "
        "the fit used and verified to hash to the frame this fit recorded. The observed "
        "column describes these children near that level and mixes ages and studies. The "
        "curve describes the reference ratio at the age its expected comprehension reaches "
        "that level. Population comparisons must state which of these questions they ask. "
        "Observed conditional comparisons also need to account for each group's ages, "
        "study composition and measurement rules. Differences alone do not establish causes."
    )


def render_reference_child_calibration(directory: str = ".") -> None:
    """Compare reference curves, study-weighted curves and sample medians.

    Select up to three ages from frame age quartiles. Study-weighted curves
    average fitted study offsets near each age while keeping child effects at
    zero. Sample medians also reflect child variation and count noise. Their
    differences do not isolate study coverage or establish calibration alone.
    """
    import pandas as pd

    manifest = read_manifest(directory)
    outcomes = []
    for suffix, label in (("u", "understood"), ("s", "spoken"), (None, "words")):
        stem = "posterior_summary_monthly" if suffix is None else f"posterior_summary_monthly_{suffix}"
        table = _read(directory, stem)
        if table is None:
            continue
        weighted = _read(directory, "posterior_summary_monthly_weighted" if suffix is None
                         else f"posterior_summary_monthly_weighted_{suffix}")
        outcomes.append((suffix, label, table, weighted))
        if suffix is None:
            break
    if not outcomes:
        print("_This fit writes no monthly summary, so the reference child cannot be set beside the sample._")
        return

    frame, reason = _verified_frame(manifest)
    if frame is None or "age" not in frame.columns:
        print(f"_The sample median is not shown because {reason or 'the frame carries no age'}._")
        return

    ages = pd.to_numeric(frame["age"], errors="coerce").dropna()
    picks = sorted({int(round(float(ages.quantile(q)))) for q in (0.25, 0.5, 0.75)})
    window = 2.0 if float(ages.max()) <= 30 else 3.0

    def ey(table, age):
        col = next((c for c in table.columns if c.startswith("Ey_median")), None)
        if col is None or table.empty:
            return None
        # The 0.6-month bound is the point: this reads the monthly summary at
        # the age asked for, and a grid that does not carry that age must give
        # nothing rather than the nearest one it happens to have.
        row = nearest_row(table, key="age_months", at=float(age), max_distance=0.6)
        return None if row is None else float(row[col])

    has_weighted = any(w is not None for _, _, _, w in outcomes)
    header = ["Age", "Outcome", "Reference child"]
    if has_weighted:
        header.append("Administration-weighted child")
    header += ["Sample median", "Administrations in window"]
    print("| " + " | ".join(header) + " |")
    print("| ---: | --- | ---: |" + (" ---: |" if has_weighted else "") + " ---: | ---: |")
    gaps = []
    for age in picks:
        near = (ages - age).abs() <= window
        for suffix, label, table, weighted in outcomes:
            col = {"u": "understood", "s": "spoken", None: None}[suffix]
            col = col if col in frame.columns else next((c for c in ("understood", "spoken") if c in frame.columns), None)
            if col is None:
                continue
            values = pd.to_numeric(frame.loc[near.values, col], errors="coerce").dropna()
            ref = ey(table, age)
            cells = [f"{age} mo", label, "—" if ref is None else f"{ref:.0f}"]
            if has_weighted:
                w = ey(weighted, age) if weighted is not None else None
                cells.append("—" if w is None else f"{w:.0f}")
            cells += ["—" if values.empty else f"{values.median():.0f}", f"{len(values):,}"]
            print("| " + " | ".join(cells) + " |")
            if ref is not None and not values.empty:
                gaps.append(ref - float(values.median()))
    print()
    largest = max(gaps, key=abs) if gaps else None
    print(
        ": The reference child is the population curve every figure and table on this page "
        "reports — zero study and child effects, the child in the *average study*. Studies "
        "are segregated by age, so the average study need not be among those sampled at a "
        "given age; the administration-weighted child re-weights the same fit to the studies "
        "that recorded the outcome near each age, and the sample median is the data. "
        + (
            f"The largest gap between the reference child and the sample here is "
            f"{largest:+.0f} words. "
            if largest is not None else ""
        )
        + "The weighted curve changes the study mixture while leaving child effects at "
        "zero. It need not match the sample median or isolate the source of any "
        "remaining gap. Read every milestone age on this page as the "
        "reference child's, and the study fans figure for where each study sits."
    )


# ---------------------------------------------------------------------------
# Sex (issue #324)
# ---------------------------------------------------------------------------

_SEX_COEFFICIENT_LABELS = {
    "beta_sex": "Girl–boy difference",
    "beta_sex_u": "Girl–boy difference, understood",
    "beta_sex_q": "Girl–boy difference, production ratio $q$",
    "beta_sex_sign": "Girl–boy difference, signed ratio",
}


def render_sex_section(
    directory: str = ".", *, ages: tuple[int, ...] | None = None
) -> None:
    """Print the sex covariate's coefficients, the girl–boy gap and by-sex ranges.

    Reads ``posterior_summary_sex_effect.csv``, ``posterior_summary_sex_difference.csv``
    and the ``posterior_summary*_by_sex.csv`` tables the engines write at fit time,
    so it describes this fit only. ``ages`` restricts the gap and range tables to
    those query ages; ``None`` shows every reported one. A fit without the covariate
    says so rather than printing an empty section.
    """
    effects = _read(directory, "posterior_summary_sex_effect")
    if effects is None:
        print(
            "_This fit carries no sex covariate (`posterior_summary_sex_effect.csv` is "
            "absent), so there are no by-sex predictions to show._"
        )
        return

    print("| Coefficient | Median (logit) | 89% interval | Odds ratio, girls to boys | P(girls ahead) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for _, row in effects.iterrows():
        label = _SEX_COEFFICIENT_LABELS.get(row["parameter"], row["parameter"])
        print(
            f"| {label} (`{row['parameter']}`) | {row['median']:+.2f} | "
            f"{row['ci_lo']:+.2f} to {row['ci_hi']:+.2f} | ×{row['odds_ratio_median']:.2f} | "
            f"{row['P_positive']:.2f} |"
        )
    print()
    differences = _read(directory, "posterior_summary_sex_difference")
    # A single-outcome engine names its one outcome in the difference table; that
    # is the only record of whether its coefficient is on words understood or said.
    single_outcome = (
        str(differences["outcome"].iloc[0])
        if differences is not None and differences["outcome"].nunique() == 1
        else None
    )
    parameters = set(effects["parameter"])
    meanings = []
    if "beta_sex" in parameters:
        verb = {"understood": "understood", "spoken": "said", "signed": "signed"}.get(
            single_outcome or "", "known"
        )
        meanings.append(f"the odds that a given word is {verb}")
    if "beta_sex_u" in parameters:
        meanings.append("for comprehension, the odds that a given word is understood")
    if parameters & {"beta_sex_q", "beta_sex_sign"}:
        meanings.append("for a ratio, the odds that a word understood is also said or signed")
    print(
        ": Each coefficient is the difference between girls and boys on the logit scale, "
        "constant in age, estimated from the children whose sex is recorded. The odds "
        "ratio is its exponential"
        + (": " + "; ".join(meanings) if meanings else "")
        + "."
    )
    print()

    if differences is not None:
        wanted = differences
        if ages is not None:
            wanted = differences[differences["age_months"].round().isin(ages)]
        print("| Outcome | Age (months) | Girls | Boys | Difference | 89% interval | P(girls ahead) |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for _, row in wanted.iterrows():
            # One precision per row, so a gap of a fraction of a word at the youngest
            # ages does not print as "+0 to +0" beside a probability near one.
            digits = _word_digits(
                row["Ey_girls_median"], row["Ey_boys_median"],
                row["Ey_difference_ci_lo"], row["Ey_difference_ci_hi"],
            )
            print(
                f"| {row['outcome']} | {row['age_months']:.0f} | "
                f"{row['Ey_girls_median']:.{digits}f} | {row['Ey_boys_median']:.{digits}f} | "
                f"{_signed_words(row['Ey_difference_median'], digits)} | "
                f"{_signed_words(row['Ey_difference_ci_lo'], digits)} to "
                f"{_signed_words(row['Ey_difference_ci_hi'], digits)} | "
                f"{row['P_girls_gt_boys']:.2f} |"
            )
        print()
        print(
            ": Expected words for the reference child — zero study and child effects — as a "
            "girl and as a boy, and the difference between them, computed draw by draw. A "
            "constant logit difference can produce an age-varying gap in expected words "
            "without an age-by-sex term. The gap need not widen throughout the age range."
        )
        print()

    # One row per outcome and age, girls and boys side by side: the comparison the
    # table exists for, which a block per sex made a reader scroll to make.
    paired: dict[tuple[str, int], dict[str, object]] = {}
    for suffix, label in (("", None), ("_u", "understood"), ("_s", "spoken"), ("_sign", "signed")):
        table = _read(directory, f"posterior_summary{suffix}_by_sex")
        if table is None or not {"Y_median", "Y_ci_lo", "Y_ci_hi"} <= set(table.columns):
            continue
        for _, row in table.iterrows():
            age = int(round(float(row["age_months"])))
            if ages is not None and age not in ages:
                continue
            paired.setdefault((label or single_outcome or "words", age), {})[str(row["sex"])] = row
    if paired:
        levels = [level for level, _ in _sex_levels()]

        def child(row) -> list[str]:
            if row is None:
                return ["—", "—"]
            return [f"{row['Y_median']:.0f}", f"{row['Y_ci_lo']:.0f}–{row['Y_ci_hi']:.0f}"]

        header = ["Outcome", "Age (months)"]
        for level in levels:
            singular = level.removesuffix("s")
            header += [f"A new {singular}", f"Nine in ten {level}"]
        print("| " + " | ".join(header) + " |")
        print("| --- | ---: |" + " ---: | ---: |" * len(levels))
        for (label, age), by_level in paired.items():
            cells = [label, f"{age}"]
            for level in levels:
                cells += child(by_level.get(level))
            print("| " + " | ".join(cells) + " |")
        print()
        print(
            ": Where one more child of that age would fall, as a girl and as a boy: the median "
            "and the range nine in ten such children are expected to fall in. Each draw "
            "samples one new child's own effect and gives that child both sexes, then draws "
            "an administration's count for each, so the two columns differ by the sex "
            "coefficient and by the count's own administration-to-administration noise — "
            "not by being different children."
        )
        print()

    print(
        "::: {.callout-note title=\"How sex enters this model\"}\n\n"
        "Sex is a covariate, not a restriction: no administration is dropped. A child "
        "whose sex is not recorded sits at the midpoint between girls and boys on the "
        "logit scale, which is also where every population figure on this page is "
        "drawn, so those figures describe a sex-balanced child rather than this pool's "
        "own mix of girls and boys. "
        + _sex_coverage_sentences(directory)
        + " The difference is also assumed constant on the logit scale across age.\n:::"
    )


def _sex_levels() -> tuple[tuple[str, float], ...]:
    from vocab_growth.models.sex_covariate import SEX_LEVELS

    return SEX_LEVELS


def _word_digits(*values) -> int:
    """Decimals for a row of word counts: one while every value is under ten words."""
    return 1 if all(abs(round(float(value), 1)) < 10 for value in values) else 0


def _signed_words(value, digits: int) -> str:
    """A signed word difference at ``digits`` decimals, a rounded zero printing as ``0``.

    Without the zero case a lower bound of -0.3 words printed as ``-0``.
    """
    rounded = round(float(value), digits)
    return "0" if rounded == 0 else f"{rounded:+.{digits}f}"


def _sex_coverage_sentences(directory: str) -> str:
    """Describe recorded sex using a rebuilt frame with the fit's matching hash.
    """
    frame, reason = _verified_frame(read_manifest(directory))
    if frame is None:
        return f"Where this fit's frame records sex is not shown because {reason}."
    return sex_coverage_sentences(frame)


def sex_coverage_sentences(frame) -> str:
    """Describe sex coverage once per study and child code.

    Distinguish wholly unrecorded studies from partially recorded ones. The model
    places missing sex at the logit midpoint; these counts disclose its scope but
    do not test the assumptions needed for that treatment.
    """
    if not {"study", "subject_id", "sex"} <= set(frame.columns):
        return "This fit's frame carries no per-child sex column, so its coverage is not shown."
    children = frame.drop_duplicates(["study", "subject_id"])
    recorded = children["sex"].notna()
    total = len(children)
    girls = int((children["sex"] == "F").sum())
    boys = int((children["sex"] == "M").sum())
    if bool(recorded.all()):
        return (
            f"Every child in this fit's frame has sex recorded ({girls:,} girls, {boys:,} "
            f"boys), so the coefficients rest on all {total:,} children."
        )
    by_study = recorded.groupby(children["study"]).agg(["sum", "size"])
    none = by_study[by_study["sum"] == 0]
    partial = by_study[(by_study["sum"] > 0) & (by_study["sum"] < by_study["size"])]
    recording = int((by_study["sum"] > 0).sum())
    sentences = [
        f"Sex is recorded for {int(recorded.sum()):,} of this fit's {total:,} children "
        f"({girls:,} girls, {boys:,} boys), from {recording} of its {len(by_study)} studies."
    ]
    if len(none):
        names = ", ".join(f"`{study}`" for study in none.index)
        count = int(none["size"].sum())
        if len(none) == 1:
            which, lean = "The study that records", "leans on its study effect to absorb its"
        else:
            which, lean = f"The {len(none)} studies that record", "lean on their study effects to absorb their"
        sentences.append(
            f"{which} none ({names}; {count:,} children) {lean} mix of girls and boys, and "
            "the coefficients assume the difference there is the one the recording studies show."
        )
    if len(partial):
        listed = [
            f"`{study}` ({int(row['size'] - row['sum']):,} of {int(row['size']):,})"
            for study, row in partial.iterrows()
        ]
        names = listed[0] if len(listed) == 1 else ", ".join(listed[:-1]) + " and " + listed[-1]
        sentences.append(
            f"Sex is missing for some children only in {names}; those children sit at the "
            "midpoint beside coded children of the same study, which is sound only if whether "
            "sex was recorded is unrelated to sex."
        )
    return " ".join(sentences)
