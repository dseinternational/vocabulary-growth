# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score a model of record against a study it was never fitted to.

Usage:

    uv run python scripts/predict_new_study.py --frame <csv> --model vg20 \
        [--study <study-id>] [--label <output-name>] [--draws 2000] [--out <dir>]

The published posterior of ``--model`` is used to predict every administration
in ``--frame``. The study must be absent from the fit. Supply its identifier
with ``--study`` if the CSV lacks a ``study`` column. Three
things are scored, in increasing order of what they test:

1. **Marginal prediction.** Each administration is predicted for an unseen child
   in an unseen study: the study offset is drawn from its fitted between-study
   scale and the child effects from theirs. Coverage of the 50% and 89%
   predictive intervals, and the probability integral transform, test the
   population curves and the two variance components together. Rows of one study
   share a study effect, so their errors are correlated and the effective number
   of independent tests is far below the row count -- which is what item 2 is for.

2. **Where the study sits.** The study's offset is estimated back out of the
   residuals and placed against the spread of the offsets the model fitted for
   the studies it did see. A new study landing inside that spread is the
   direct test of the reference-child estimand.

3. **Within-child prediction.** For children with a recorded t1 and a later t2, the first visit is
   conditioned on and the second predicted. This is the only test here of the
   between-child scales and of the correlation between a child's comprehension
   standing and their conversion of comprehension into speech, which the fitted
   pool identifies largely through its own repeat visits. Each child is
   conditioned on their own first visit alone; the study offset is carried in
   the candidate set rather than estimated from the other children, because
   both visits share it and only its sum with the child effect is identified
   from one visit. The per-child log predictive density of the second visit is
   written alongside the coverage, under two conditionings -- on both visit-1
   outcomes, and on visit-1 comprehension alone -- so that models with and
   without a child-effect correlation can be compared on the task the
   correlation exists for.

Nothing is refitted. The frame is never written into ``data/``; registering it
there would change every Down syndrome prepared-frame hash and destroy the
out-of-sample property this script exists to exploit. See issue #288. The
controls and null simulations that say how these scores should be read live in
``scripts/predict_new_study_checks.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from scipy.stats import betabinom

from vocab_growth.analysis_frames import analysis_frame_hash, build_analysis_frame
from vocab_growth.comparisons_provenance import fit_manifest_fingerprint
from vocab_growth.data_utils import validate_subject_ids
from vocab_growth.environment import output_root, set_output_root
from vocab_growth.fit_consumers import (
    add_allow_stale_argument,
    require_current_fit,
)
from vocab_growth.models.build_utils import require_valid_counts
from vocab_growth.models.definitions import MODEL_REGISTRY, ModelType, Outcome
from vocab_growth.models.observation_arrays import sex_contrast_codes
from vocab_growth.models.subject_effects import slope_reference_age
from vocab_growth.predictive_mixtures import conditioned_resample, importance_weights

EPSILON = 1e-6
AGE_BANDS = [0, 20, 24, 30, 36, 200]
LPD_COLUMNS = (
    "lpd_understood_given_both",
    "lpd_spoken_given_both",
    "lpd_understood_given_understood",
    "lpd_spoken_given_understood",
)


def _model_dir(model_key: str, root: str) -> str:
    d = MODEL_REGISTRY[model_key]
    return os.path.join(root, "models", f"{d.model_id}-{d.config_name}")


def _interp_draws(
    x_plot: np.ndarray, values: np.ndarray, ages: np.ndarray
) -> np.ndarray:
    """Interpolate ``values`` (draws x plot_id) onto ``ages``; returns draws x n."""
    if not np.all(np.isfinite(ages) & (ages >= x_plot[0]) & (ages <= x_plot[-1])):
        raise ValueError(
            f"Prediction ages must lie on the fitted grid ({x_plot[0]:g} to {x_plot[-1]:g} months)."
        )
    out = np.empty((values.shape[0], ages.size), dtype=float)
    for i in range(values.shape[0]):
        out[i] = np.interp(ages, x_plot, values[i])
    return out


def _flat(posterior, name: str) -> np.ndarray:
    v = np.asarray(posterior[name])
    return v.reshape(-1, *v.shape[2:])


def _rho(posterior, draws) -> np.ndarray:
    """Child-effect correlation, or zero for a model that does not carry one.

    VG09, VG10 and VG16 give a child independent comprehension and conversion
    effects; VG20 and VG22 estimate the correlation between them. Treating an
    absent ``rho_uq`` as zero is what those models assume, not a convenience.
    """
    if "rho_uq" in posterior.data_vars:
        return np.clip(_flat(posterior, "rho_uq")[draws], -0.999, 0.999)
    return np.zeros(len(draws))


def child_structure(posterior, definition) -> str:
    """Which child-effect form the fitted model carries.

    ``factor``  -- VG22: one rank-r draw supplies an intercept and a slope for
                   both outcomes, coupled through the fitted loading matrix.
    ``slope``   -- VG19: an independent 2x2 (intercept, slope) block per outcome.
    ``constant``-- VG09/VG10/VG16/VG20: a time-constant pair, correlated only if
                   the model estimates ``rho_uq``.
    ``univariate`` -- one time-constant child effect on the outcome.
    ``none``    -- no child effects.

    Detected from the trace by the names each construction emits, matching
    ``common_bivariate._child_slope_block`` and ``_unseen_child_factor_deltas``.
    """
    v = posterior.data_vars
    if "subject_factor_loadings" in v:
        return "factor"
    if {"tau_subj_u_0", "tau_subj_u_1", "tau_subj_u_rho"} <= set(v):
        return "slope"
    if "tau_subject" in v:
        return "univariate"
    if "tau_subj_u" in v:
        return "constant"
    return "none"


def child_ref_age(structure: str, definition) -> float:
    """Reference age the child slope is centred on, in months."""
    if structure == "factor":
        return float(definition.subject_factor.ref_age_months)
    if structure == "slope":
        return slope_reference_age(definition)
    return 0.0


def draw_child_params(posterior, definition, structure, draws, rng, shape):
    """Draw unseen children as ``(b0_u, b1_u, b0_q, b1_q)``, trailing axis 4.

    A time-constant child is the same object with both slopes at zero, so every
    downstream expression is ``b0 + b1 * (age - ref) / 12`` regardless of model.
    The constructions mirror the engine's own unseen-child helpers exactly.
    """
    out = np.zeros((*shape, 4), dtype=float)
    if structure == "none":
        return out
    d = draws
    exp = (Ellipsis,) + (None,) * (len(shape) - 1)

    if structure == "univariate":
        out[..., 0] = rng.standard_normal(shape) * _flat(posterior, "tau_subject")[d][exp]
        return out

    if structure == "factor":
        # b = L z, with L the fitted loadings and z a fresh standard normal per
        # child; indices 0,1 are the understood intercept and slope and 2,3 the
        # ratio's, matching `_unseen_child_factor_deltas`.
        loadings = _flat(posterior, "subject_factor_loadings")[d]  # (draw, 4, rank)
        rank = loadings.shape[-1]
        z = rng.standard_normal((*shape, rank))
        return np.einsum("dij,d...j->d...i", loadings, z)

    if structure == "slope":
        for i, name in ((0, "tau_subj_u"), (2, "tau_subj_q")):
            tau0 = _flat(posterior, f"{name}_0")[d][exp]
            tau1 = _flat(posterior, f"{name}_1")[d][exp]
            rho = np.clip(_flat(posterior, f"{name}_rho")[d][exp], -0.999, 0.999)
            z0 = rng.standard_normal(shape)
            z1 = rng.standard_normal(shape)
            out[..., i] = tau0 * z0
            out[..., i + 1] = tau1 * (rho * z0 + np.sqrt(1.0 - rho**2) * z1)
        return out

    t_su = _flat(posterior, "tau_subj_u")[d][exp]
    t_sq = _flat(posterior, "tau_subj_q")[d][exp] if "tau_subj_q" in posterior.data_vars else 0.0
    rho = _rho(posterior, d)[exp]
    zu = rng.standard_normal(shape)
    zq = rng.standard_normal(shape)
    out[..., 0] = zu * t_su
    out[..., 2] = (rho * zu + np.sqrt(1.0 - rho**2) * zq) * t_sq
    return out


def child_deltas(params, ages, ref):
    """``(delta_u, delta_q)`` for child parameters evaluated at ``ages``."""
    d = (np.asarray(ages, dtype=float) - ref) / 12.0
    return params[..., 0] + params[..., 1] * d, params[..., 2] + params[..., 3] * d


def _betabinom_draw(rng, n, p, kappa):
    p = np.clip(p, EPSILON, 1.0 - EPSILON)
    theta = rng.beta(p * kappa, (1.0 - p) * kappa)
    return rng.binomial(np.asarray(n, dtype=np.int64), theta)


def _pit(sample: np.ndarray, observed: float, rng) -> float:
    """Randomised PIT, which is uniform under a correct discrete predictive."""
    below = float(np.mean(sample < observed))
    equal = float(np.mean(sample == observed))
    return below + equal * float(rng.random())


def _coverage_table(df: pd.DataFrame, group: str) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(group, observed=True):
        rows.append(
            {
                group: str(key),
                "n": int(len(g)),
                "children": int(g["subject_id"].nunique()),
                "cover50": round(float(g["in50"].mean()), 3),
                "cover89": round(float(g["in89"].mean()), 3),
                "median_pit": round(float(g["pit"].median()), 3),
                "obs_median": round(float(g["observed"].median()), 1),
                "pred_median": round(float(g["pred_median"].median()), 1),
            }
        )
    return pd.DataFrame(rows)


def engine_profile(posterior) -> dict:
    """Variable names for the engine that produced this trace.

    The bivariate engines name the comprehension logit ``f_u_plot`` and carry a
    conditional-ratio logit ``h_plot`` and two between-study scales. The
    univariate engines (VG01-VG04, VG11, VG12) name theirs ``f_plot``, have one
    outcome and, for the non-RE ones, no random effects at all.
    """
    v = set(posterior.data_vars)
    if "f_u_plot" in v:
        return {
            "f": "f_u_plot",
            "h": "h_plot",
            "ku": "kappa_u_plot",
            "ks": "kappa_s_plot",
            "tau_u": "tau_u" if "tau_u" in v else None,
            "tau_q": "tau_q" if "tau_q" in v else None,
            "bivariate": True,
        }
    return {
        "f": "f_plot",
        "h": None,
        "ku": "kappa_plot",
        "ks": None,
        "tau_u": "tau" if "tau" in v else None,
        "tau_q": None,
        "bivariate": False,
    }


def _curve_draws(post, x_plot, frame, draws, profile, key):
    """Interpolate a fitted curve and include the row's sex contrast on each logit."""
    values = _flat(post, profile[key])[draws]
    curve = _interp_draws(x_plot, values, frame["age"].to_numpy(dtype=float))
    if key not in ("f", "h") or "sex" not in frame:
        return curve
    coefficient = "beta_sex_q" if key == "h" else (
        "beta_sex_u" if profile["f"] == "f_u_plot" else "beta_sex"
    )
    if coefficient in post.data_vars:
        contrast = sex_contrast_codes(frame, allow_unknown=True)
        curve += _flat(post, coefficient)[draws, None] * contrast
    return curve


def _study_draw(posterior, name, draws, rng, shape):
    """Study offsets at the fitted between-study scale, leading axis the draws."""
    if name is None:
        return np.zeros(shape)
    scale = _flat(posterior, name)[draws].reshape(-1, *([1] * (len(shape) - 1)))
    return rng.standard_normal(shape) * scale


def marginal_prediction(post, x_plot, frame, draws, rng, n_trials, definition):
    """Item 1: predict every row for an unseen child in an unseen study."""
    prof = engine_profile(post)
    structure = child_structure(post, definition)
    ref = child_ref_age(structure, definition)
    ages = frame["age"].to_numpy(dtype=float)
    f_u = _curve_draws(post, x_plot, frame, draws, prof, "f")
    k_u = _curve_draws(post, x_plot, frame, draws, prof, "ku")
    n_draw = f_u.shape[0]
    codes, _ = pd.factorize(frame["subject_id"])
    n_child = int(codes.max()) + 1

    params = draw_child_params(
        post, definition, structure, draws, rng, (n_draw, n_child)
    )
    du_child, dq_child = child_deltas(params[:, codes, :], ages, ref)
    du_study = _study_draw(post, prof["tau_u"], draws, rng, (n_draw, 1))
    p_u = expit(f_u + du_study + du_child)
    y_u = _betabinom_draw(rng, n_trials, p_u, k_u)

    series = [("understood", y_u, frame["understood"].to_numpy())]
    if prof["bivariate"]:
        h = _curve_draws(post, x_plot, frame, draws, prof, "h")
        k_s = _curve_draws(post, x_plot, frame, draws, prof, "ks")
        q = expit(
            h + _study_draw(post, prof["tau_q"], draws, rng, (n_draw, 1)) + dq_child
        )
        series.append(
            (
                "spoken_joint",
                _betabinom_draw(rng, y_u, q, k_s),
                frame["spoken"].to_numpy(),
            )
        )
        conditional, conditional_ess = conditioned_resample(
            _betabinom_draw(rng, frame["understood"].to_numpy()[None, :], q, k_s),
            betabinom.logpmf(frame["understood"].to_numpy()[None, :], n_trials,
                            p_u * k_u, (1 - p_u) * k_u),
            rng, return_ess=True,
        )
        series.append(
            (
                "spoken_given_observed_understood",
                conditional,
                frame["spoken"].to_numpy(),
            )
        )

    out = []
    for name, sample, observed in series:
        lo50, hi50 = np.percentile(sample, [25, 75], axis=0)
        lo89, hi89 = np.percentile(sample, [5.5, 94.5], axis=0)
        out.append(
            pd.DataFrame(
                {
                    "outcome": name,
                    "importance_weight_ess": conditional_ess if name == "spoken_given_observed_understood" else np.nan,
                    "subject_id": frame["subject_id"].to_numpy(),
                    "timepoint": frame["timepoint"].to_numpy(),
                    "age": frame["age"].to_numpy(),
                    "observed": observed,
                    "pred_median": np.median(sample, axis=0),
                    "lo89": lo89,
                    "hi89": hi89,
                    "in50": (observed >= lo50) & (observed <= hi50),
                    "in89": (observed >= lo89) & (observed <= hi89),
                    "pit": [
                        _pit(sample[:, i], observed[i], rng)
                        for i in range(len(observed))
                    ],
                    "pred_over_form": np.mean(
                        sample > frame["survey_vocab_max"].to_numpy(), axis=0
                    ),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def study_offset(post, x_plot, frame, draws, n_trials, definition, n_nodes=25):
    """Item 2: recover the study's own offset and place it against the fitted spread.

    A profile likelihood, not a moment estimate. The obvious estimator -- the mean
    of each row's empirical logit residual -- is unusable here: a study with a
    floor has rows at zero, ``logit`` is undefined there, and any continuity
    correction puts those rows at an extreme value that then dominates the mean.
    On ``us_03`` that estimator read -0.96 where 30 zero rows of 287 supplied more
    than half the displacement. Instead the offset is profiled over a grid, with
    the child effect integrated out by Gauss-Hermite quadrature, which handles a
    zero count as the ordinary Beta-Binomial event it is.

    The child effect is integrated as a
    single Gaussian at its marginal scale for the frame's median age; for a
    slope or factor model that scale is age-varying, so this is inexact for
    them. And every row is integrated independently, so two visits of one child
    are treated as two children. That independence approximation can change the
    point estimate and understate its uncertainty on a frame with repeat visits.
    The speech profile also averages the child conversion effect over its prior
    distribution. When comprehension and conversion are correlated, it omits
    the information the observed comprehension count gives about conversion.
    The reference for sampling error is the
    simulation in ``predict_new_study_checks.py null``, which carries the
    frame's own visit structure, not the interval reported here.
    """
    prof = engine_profile(post)
    structure = child_structure(post, definition)
    ref = child_ref_age(structure, definition)
    ages = frame["age"].to_numpy(dtype=float)
    f_u = _curve_draws(post, x_plot, frame, draws, prof, "f").mean(axis=0)
    k_u = _curve_draws(post, x_plot, frame, draws, prof, "ku").mean(axis=0)

    rng0 = np.random.default_rng(0)
    probe = draw_child_params(
        post, definition, structure, draws, rng0, (len(draws), 400)
    )
    du_probe, dq_probe = child_deltas(probe, np.full(400, float(np.median(ages))), ref)
    t_su = float(du_probe.std()) if structure != "none" else 0.0
    t_sq = float(dq_probe.std()) if structure != "none" else 0.0

    nodes, weights = np.polynomial.hermite_e.hermegauss(n_nodes)
    weights = weights / weights.sum()

    def profile(centre, kappa, counts, trials, tau):
        grid = np.arange(-2.5, 2.51, 0.02)
        ll = np.empty(grid.size)
        for j, delta in enumerate(grid):
            p = expit(centre[None, :] + delta + tau * nodes[:, None])
            p = np.clip(p, EPSILON, 1 - EPSILON)
            lp = betabinom.logpmf(
                counts[None, :],
                trials[None, :],
                p * kappa[None, :],
                (1 - p) * kappa[None, :],
            )
            ll[j] = np.sum(np.log(np.einsum("i,ij->j", weights, np.exp(lp)) + 1e-300))
        best = int(np.argmax(ll))
        keep = grid[ll >= ll[best] - 1.92]
        return float(grid[best]), float(keep.min()), float(keep.max()), float(ll[best])

    y_u = frame["understood"].to_numpy(dtype=np.int64)
    trials_u = np.full(y_u.size, n_trials, dtype=np.int64)
    fitted_u = "delta_u" if prof["bivariate"] else "delta"
    jobs = [("understood", f_u, k_u, y_u, trials_u, t_su, prof["tau_u"], fitted_u)]
    # A comprehension-only frame (``load_frame(require_spoken=False)``) has no
    # spoken count, so it has no production-ratio offset to profile.
    if prof["bivariate"] and "spoken" in frame and np.any(y_u > 0):
        h = _curve_draws(post, x_plot, frame, draws, prof, "h").mean(axis=0)
        k_s = _curve_draws(post, x_plot, frame, draws, prof, "ks").mean(axis=0)
        ok = y_u > 0
        jobs.append(
            (
                "production_ratio",
                h[ok],
                k_s[ok],
                frame["spoken"].to_numpy(dtype=np.int64)[ok],
                y_u[ok],
                t_sq,
                prof["tau_q"],
                "delta_q",
            )
        )

    rows = []
    for name, centre, kappa, counts, trials, tau, _scale, fitted_name in jobs:
        est, lo, hi, ll_max = profile(centre, kappa, counts, trials, tau)
        row = {
            "quantity": name,
            "n_rows": int(counts.size),
            "estimated_offset": round(est, 3),
            "ci95_lo": round(lo, 3),
            "ci95_hi": round(hi, 3),
            "max_loglik": round(ll_max, 3),
        }
        if fitted_name in post.data_vars:
            fitted = _flat(post, fitted_name).mean(axis=0)
            row.update(
                {
                    "fitted_studies_min": round(float(fitted.min()), 3),
                    "fitted_studies_max": round(float(fitted.max()), 3),
                    "fitted_studies_sd": round(float(fitted.std(ddof=1)), 3),
                    "inside_fitted_range": bool(fitted.min() <= est <= fitted.max()),
                    "n_fitted_studies_below": int((fitted < est).sum()),
                }
            )
        else:
            row["fitted_studies_min"] = np.nan
            row["inside_fitted_range"] = None
        rows.append(row)
    return pd.DataFrame(rows)


def _normalised(logw):
    logw = logw - logw.max(axis=2, keepdims=True)
    w = np.exp(logw)
    return w / w.sum(axis=2, keepdims=True)


def paired_visits(frame: pd.DataFrame) -> pd.DataFrame:
    """Select one t1 and one t2, allowing ages rounded to the same month."""
    if "timepoint" not in frame:
        return frame.iloc[:0]
    visits = frame.loc[frame["timepoint"].isin(["t1", "t2"])].sort_values(
        ["subject_id", "age", "timepoint"]
    )
    return visits.groupby("subject_id").filter(
        lambda group: list(group["timepoint"]) == ["t1", "t2"]
    )


def within_child(
    post, x_plot, frame, draws, rng, n_trials, definition, n_candidates=160, chunk=250
):
    """Predict visit two using a mixture conditioned on visit one.

    Candidate weights span population parameters, child effects and study
    effects. Speech densities and the conditional speech sample also condition
    on observed comprehension at visit two. The joint speech sample instead
    uses a simulated comprehension count and is a history-only prediction.
    Each child's conditioning analysis is separate, rather than a joint update
    using all children from the new study.
    """
    prof = engine_profile(post)
    if not prof["bivariate"]:
        return pd.DataFrame(), pd.DataFrame()
    structure = child_structure(post, definition)
    if structure == "none":
        return pd.DataFrame(), pd.DataFrame()
    ref = child_ref_age(structure, definition)

    pairs = paired_visits(frame)
    if pairs.empty:
        return pd.DataFrame(), pd.DataFrame()
    first = pairs.groupby("subject_id").first().reset_index()
    second = pairs.groupby("subject_id").last().reset_index()

    a1 = first["age"].to_numpy(dtype=float)
    a2 = second["age"].to_numpy(dtype=float)
    y_u1 = first["understood"].to_numpy()[None, :, None]
    y_s1 = first["spoken"].to_numpy()[None, :, None]
    y_u2 = second["understood"].to_numpy()[None, :, None]
    y_s2 = second["spoken"].to_numpy()[None, :, None]

    nd, nc, nk = len(draws), len(first), n_candidates
    interpolated = {
        (key, visit): _curve_draws(post, x_plot, visits, draws, prof, key)
        for key in ("f", "h", "ku", "ks") for visit, visits in ((1, first), (2, second))
    }
    sample_u = np.empty((nd, nc), dtype=np.int64)
    sample_s = np.empty((nd, nc), dtype=np.int64)
    sample_s_cond = np.empty((nd, nc), dtype=np.int64)
    dens = {name: np.empty(nc) for name in LPD_COLUMNS}
    ess_names = ("history_both", "history_understood", "history_both_u2", "history_understood_u2")
    weight_ess = np.empty((nc, len(ess_names)))

    # Process one child at a time. Weights span both parameter draws and child
    # candidates. Normalising within each parameter draw would discard the
    # information the first visit supplies about the population parameters.
    for child in range(nc):
        candidates = {name: [] for name in ("lu1", "ls1", "lu2", "ls2", "p2", "q2", "ku2", "ks2")}
        for start in range(0, nd, chunk):
            d = draws[start : start + chunk]
            m = len(d)
            def at(key, visit, start=start, m=m, child=child):
                return interpolated[key, visit][start:start + m, child:child + 1]
            f1, f2 = at("f", 1), at("f", 2)
            h1, h2 = at("h", 1), at("h", 2)
            ku1, ku2 = at("ku", 1), at("ku", 2)
            ks1, ks2 = at("ks", 1), at("ks", 2)
            params = draw_child_params(post, definition, structure, d, rng, (m, nk))
            params[..., 0] += _study_draw(post, prof["tau_u"], d, rng, (m, nk))
            params[..., 2] += _study_draw(post, prof["tau_q"], d, rng, (m, nk))
            cu1, cq1 = child_deltas(params, a1[child], ref)
            cu2, cq2 = child_deltas(params, a2[child], ref)
            p1, q1 = (np.clip(expit(x), EPSILON, 1 - EPSILON) for x in (f1 + cu1, h1 + cq1))
            p2, q2 = (np.clip(expit(x), EPSILON, 1 - EPSILON) for x in (f2 + cu2, h2 + cq2))
            values = {
                "lu1": betabinom.logpmf(y_u1[0, child, 0], n_trials, p1 * ku1, (1 - p1) * ku1),
                "ls1": betabinom.logpmf(y_s1[0, child, 0], y_u1[0, child, 0], q1 * ks1, (1 - q1) * ks1),
                "lu2": betabinom.logpmf(y_u2[0, child, 0], n_trials, p2 * ku2, (1 - p2) * ku2),
                "ls2": betabinom.logpmf(y_s2[0, child, 0], y_u2[0, child, 0], q2 * ks2, (1 - q2) * ks2),
                "p2": p2, "q2": q2, "ku2": np.broadcast_to(ku2, p2.shape),
                "ks2": np.broadcast_to(ks2, p2.shape),
            }
            for name, value in values.items():
                candidates[name].append(value.ravel())
        v = {name: np.concatenate(parts) for name, parts in candidates.items()}
        both = v["lu1"] + v["ls1"]
        weights, weight_ess[child] = importance_weights(
            np.column_stack([both, v["lu1"], both + v["lu2"], v["lu1"] + v["lu2"]]),
            label=f"visit-two prediction for child {first['subject_id'].iloc[child]}",
        )
        for suffix, history in (("both", both), ("understood", v["lu1"])):
            history_norm = logsumexp(history)
            parent_norm = logsumexp(history + v["lu2"])
            dens[f"lpd_understood_given_{suffix}"][child] = parent_norm - history_norm
            # Speech additionally conditions on comprehension at visit two.
            dens[f"lpd_spoken_given_{suffix}"][child] = logsumexp(history + v["lu2"] + v["ls2"]) - parent_norm
        selected = rng.choice(len(weights), size=nd, p=weights[:, 0])
        u = _betabinom_draw(rng, n_trials, v["p2"][selected], v["ku2"][selected])
        sample_u[:, child] = u
        sample_s[:, child] = _betabinom_draw(rng, u, v["q2"][selected], v["ks2"][selected])
        selected_cond = rng.choice(len(weights), size=nd, p=weights[:, 2])
        sample_s_cond[:, child] = _betabinom_draw(
            rng, y_u2[0, child, 0], v["q2"][selected_cond], v["ks2"][selected_cond]
        )

    out = []
    for name, t1_column, sample, observed in (
        ("understood", "understood", sample_u, second["understood"].to_numpy()),
        ("spoken_joint", "spoken", sample_s, second["spoken"].to_numpy()),
        (
            "spoken_given_observed_understood",
            "spoken",
            sample_s_cond,
            second["spoken"].to_numpy(),
        ),
    ):
        lo50, hi50 = np.percentile(sample, [25, 75], axis=0)
        lo89, hi89 = np.percentile(sample, [5.5, 94.5], axis=0)
        out.append(
            pd.DataFrame(
                {
                    "outcome": name,
                    "subject_id": second["subject_id"].to_numpy(),
                    "age_t1": a1,
                    "age_t2": a2,
                    "importance_weight_ess": weight_ess[:, 2 if name == "spoken_given_observed_understood" else 0],
                    "observed_t1": first[t1_column].to_numpy(),
                    "observed": observed,
                    "pred_median": np.median(sample, axis=0),
                    "in50": (observed >= lo50) & (observed <= hi50),
                    "in89": (observed >= lo89) & (observed <= hi89),
                    "pit": [
                        _pit(sample[:, i], observed[i], rng)
                        for i in range(len(observed))
                    ],
                }
            )
        )
    lpd = pd.DataFrame(
        {
            "subject_id": second["subject_id"].to_numpy(),
            "age_t1": a1,
            "age_t2": a2,
            **dens,
            **{f"importance_weight_ess_{name}": weight_ess[:, i] for i, name in enumerate(ess_names)},
        }
    )
    return pd.concat(out, ignore_index=True), lpd


def _training_studies(model_key: str, model_dir: str) -> tuple[set[str], str]:
    """The case-folded studies in this fit, which may be archived, and their source."""
    manifest = Path(model_dir) / "fit_manifest.json"
    if not manifest.is_file():
        raise ValueError(f"{model_key}: the fit manifest is missing. Training study membership is unknown.")
    data = json.loads(manifest.read_text(encoding="utf-8")).get("data", {})
    counts = data.get("source_row_counts")
    if (isinstance(counts, dict) and counts
            and all(type(n) is int and n >= 0 for n in counts.values())
            and sum(counts.values()) == data.get("rows") and data["rows"] > 0):
        studies = [name for name, n in counts.items() if n > 0]
        source = "fit_manifest.data.source_row_counts"
    else:
        frame, _ = build_analysis_frame(model_key, MODEL_REGISTRY[model_key])
        if analysis_frame_hash(frame) != data.get("analysis_frame_hash"):
            raise ValueError(f"{model_key}: cannot verify training studies against this fit's analysis frame.")
        studies = frame["study"].unique()
        source = "verified analysis frame"
    return {str(name).strip().casefold() for name in studies}, source


def _external_study_check(study: str, model_key: str, model_dir: str) -> str:
    studies, source = _training_studies(model_key, model_dir)
    if study.casefold() in studies:
        raise ValueError(f"{model_key} was fitted on study {study!r}. Its data cannot score external predictions.")
    return source


def _in_sample_study_check(study: str, model_key: str, model_dir: str) -> str:
    studies, source = _training_studies(model_key, model_dir)
    if study.casefold() not in studies:
        raise ValueError(f"{model_key} was not fitted on study {study!r}, so its profile is not in-sample.")
    return source


def load_frame(
    path: str, *, require_spoken: bool = True, n_trials: int | None = None,
    study: str | None = None, external_fits: dict[str, str] | None = None,
    in_sample_fits: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Read complete observations for the requested outcomes on this form.

    Paired speech scoring needs a whole spoken count within comprehension.
    A comprehension-only analysis keeps all usable comprehension counts,
    including those without speech. A produced union cannot substitute for speech.
    Use raw counts on the fitted reference scale. A shorter form constrains the
    observed counts. It does not rescale them or censor predictions. When supplied,
    n_trials also bounds every count that can enter the fitted count likelihood.

    The study must be absent from every fit in external_fits. Only a descriptive
    profile may pass in_sample_fits instead, whose fits must all include it.
    """
    frame = pd.read_csv(path)
    study = study.strip() if study else None
    supplied_study = study
    if "study" in frame:
        labels = frame["study"].astype("string").str.strip().replace("", pd.NA)
        if labels.str.casefold().nunique(dropna=False) > 1:
            raise ValueError("Supply one study per file. The prediction draws one shared study effect.")
        if labels.notna().any():
            study = str(labels.dropna().iloc[0])
            if supplied_study and supplied_study.casefold() != study.casefold():
                raise ValueError(f"--study {supplied_study!r} conflicts with the CSV study {study!r}.")
    provenance = {}
    fits, check = (
        (in_sample_fits, _in_sample_study_check) if in_sample_fits
        else (external_fits, _external_study_check)
    )
    if fits:
        if not study:
            raise ValueError("Supply --study with the source study identifier when the CSV has no study identifier.")
        provenance = {
            "study": study,
            "study_id_source": "--study" if supplied_study else "CSV study column",
            "training_studies_checked": {
                key: check(study, key, directory) for key, directory in fits.items()
            },
        }
    has_spoken = "spoken" in frame and bool(frame["spoken"].notna().any())
    if require_spoken and not has_spoken:
        raise ValueError(
            f"{path} has no spoken count, so its rows cannot be scored for speech. "
            "Comprehension-only scoring remains available."
        )
    exceeding = frame["understood"] > frame["survey_vocab_max"]
    over_form = int(exceeding.sum())
    kept = frame.loc[~exceeding].copy()
    outcomes = ["understood", "spoken"] if require_spoken else ["understood"]
    if not require_spoken:
        kept = kept.drop(columns="spoken", errors="ignore")
    complete = kept[outcomes].notna().all(axis=1)
    incomplete = int((~complete).sum())
    kept = kept.loc[complete].copy()
    if kept.empty:
        raise ValueError("The frame has no complete rows within the form ceiling.")
    validate_subject_ids(kept)
    if not np.isfinite(kept["survey_vocab_max"]).all():
        raise ValueError("Every scored row needs a finite form ceiling.")
    count_limit = n_trials if n_trials is not None else kept["survey_vocab_max"].max()
    for outcome in outcomes:
        require_valid_counts(kept[outcome].to_numpy(), outcome, count_limit)
        kept[outcome] = kept[outcome].astype(np.int64)
    if require_spoken and (kept["spoken"] > kept["understood"]).any():
        raise ValueError("A paired speech count cannot exceed the understood count.")
    if "sex" in kept:
        # Resolve a child's sex across visits before taking any visit or age subset.
        study = kept["study"] if "study" in kept else ""
        codes = sex_contrast_codes(kept.assign(study=study), allow_unknown=True)
        kept["sex"] = pd.Series(codes, index=kept.index).map({0.5: "F", -0.5: "M"})
    if "timepoint" not in kept:
        kept["timepoint"] = "t1"
    counts = {
        **provenance,
        "rows_in_file": int(len(frame)),
        "rows_dropped_exceeding_form": int(over_form),
        "rows_dropped_missing_outcome": incomplete,
        "rows_scored": int(len(kept)),
        "children": int(kept["subject_id"].nunique()),
        "outcomes_scored": outcomes,
    }
    return kept.reset_index(drop=True), counts


def supports_new_study_prediction(definition) -> bool:
    """The scorer implements comprehension alone and the nested speech likelihood."""
    if definition.model_type is ModelType.UNIVARIATE:
        return definition.outcome is Outcome.UNDERSTOOD
    return definition.model_type is ModelType.BIVARIATE and not definition.use_cross_lag


def load_posterior(model_key: str, root: str, *, allow_stale: bool = False):
    """The model of record's posterior, its plot grid and its total draw count."""
    if not supports_new_study_prediction(MODEL_REGISTRY[model_key]):
        raise ValueError(f"{model_key}: the scorer requires a comprehension model or a nested "
                         "comprehension and speech model without a cross-lag.")
    mdir = _model_dir(model_key, root)
    # Out-of-sample coverage is a claim about a fit predicting an unseen study.
    # If the fit's own frame has moved, the claim is about a model that no
    # longer exists (issue #266 finding 1).
    require_current_fit(
        model_key, mdir, consumer="predict_new_study.py", allow_stale=allow_stale
    )
    tree = az.from_netcdf(os.path.join(mdir, "trace.nc"))
    post = tree["posterior"]
    x_plot = np.asarray(tree["constant_data"]["X_plot"]).ravel()
    # Any sampled variable gives the draw count; univariate models carry no tau_u.
    first = np.asarray(post[next(iter(post.data_vars))])
    total = int(first.shape[0]) * int(first.shape[1])
    return mdir, post, x_plot, total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frame", required=True, help="CSV of the unseen study")
    ap.add_argument("--study", help="source study identifier, required when absent from the CSV")
    ap.add_argument("--model", default="vg20", choices=[
        key for key, definition in MODEL_REGISTRY.items() if supports_new_study_prediction(definition)
    ])
    ap.add_argument("--label", default=None, help="name for the output directory")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260903)
    ap.add_argument("--out", default=None)
    add_allow_stale_argument(ap)
    args = ap.parse_args()

    set_output_root(args.out)
    root = output_root()
    definition = MODEL_REGISTRY[args.model]
    n_trials = definition.n_trials

    kept, counts = load_frame(
        args.frame, require_spoken=definition.model_type is ModelType.BIVARIATE, n_trials=n_trials,
        study=args.study, external_fits={args.model: _model_dir(args.model, root)},
    )
    print(
        f"[frame] {args.frame}: {counts['rows_in_file']} rows; dropped "
        f"{counts['rows_dropped_exceeding_form']} exceeding the form and "
        f"{counts['rows_dropped_missing_outcome']} missing an outcome"
    )
    print(
        f"[frame] scoring {counts['rows_scored']} rows, {counts['children']} children"
    )

    mdir, post, x_plot, total = load_posterior(
        args.model, root, allow_stale=args.allow_stale_fit
    )
    rng = np.random.default_rng(args.seed)
    draws = rng.choice(total, size=min(args.draws, total), replace=False)
    print(f"[trace] {mdir}: {total} draws, using {draws.size}")

    label = args.label or os.path.splitext(os.path.basename(args.frame))[0]
    odir = os.path.join(root, "comparisons", "oos", label)
    os.makedirs(odir, exist_ok=True)

    marg = marginal_prediction(post, x_plot, kept, draws, rng, n_trials, definition)
    marg.to_csv(os.path.join(odir, f"oos_marginal_{args.model}.csv"), index=False)
    marg["age_band"] = pd.cut(marg["age"], AGE_BANDS, right=False)
    cov = pd.concat(
        [
            _coverage_table(g.assign(outcome=k), "outcome").assign(scope="all")
            for k, g in marg.groupby("outcome", observed=True)
        ]
        + [
            _coverage_table(g, "age_band").assign(scope=k)
            for k, g in marg.groupby("outcome", observed=True)
        ],
        ignore_index=True,
    )
    cov.to_csv(os.path.join(odir, f"oos_coverage_{args.model}.csv"), index=False)

    off = study_offset(post, x_plot, kept, draws, n_trials, definition)
    off.to_csv(os.path.join(odir, f"oos_study_offset_{args.model}.csv"), index=False)

    cond, lpd = within_child(post, x_plot, kept, draws, rng, n_trials, definition)
    cond_cov = _coverage_table(cond, "outcome") if not cond.empty else pd.DataFrame()
    for stem, table in (
        ("oos_within_child", cond), ("oos_within_child_coverage", cond_cov), ("oos_within_child_lpd", lpd)
    ):
        path = Path(odir) / f"{stem}_{args.model}.csv"
        if table.empty:
            # Collation discovers these model-specific tables by filename.
            path.unlink(missing_ok=True)
        else:
            table.to_csv(path, index=False)

    manifest = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "model": args.model,
        "model_dir": mdir,
        "frame": os.path.abspath(args.frame),
        "frame_sha256": hashlib.sha256(open(args.frame, "rb").read()).hexdigest(),
        **counts,
        "posterior_draws_used": int(draws.size),
        "seed": args.seed,
        "n_trials": int(n_trials),
        "coverage_age_bands": AGE_BANDS,
        "within_child_candidates": 160,
    }
    fit_manifest = os.path.join(mdir, "fit_manifest.json")
    if os.path.exists(fit_manifest):
        with open(fit_manifest, encoding="utf-8") as fh:
            fm = json.load(fh)
        manifest["contributing_fit"] = {
            **fit_manifest_fingerprint(mdir),
            "sampling_config": fm.get("sampling", {}).get("configuration_name"),
        }
    with open(
        os.path.join(odir, f"oos_manifest_{args.model}.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump(manifest, fh, indent=2)

    print(f"\n[written] {odir}")
    print("\n=== marginal coverage (nominal 0.50 / 0.89)")
    print(cov[cov["scope"] == "all"].to_string(index=False))
    print("\n=== study offset against the fitted spread")
    print(off.to_string(index=False))
    if not cond.empty:
        print("\n=== second visit predicted from the first")
        print(cond_cov.to_string(index=False))
        print("\n=== second-visit log predictive density, summed over children")
        print(lpd[list(LPD_COLUMNS)].sum().round(2).to_string())


if __name__ == "__main__":
    main()
