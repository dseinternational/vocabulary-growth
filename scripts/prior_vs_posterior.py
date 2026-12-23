# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Per-model prior-vs-posterior overlay plots for the headline parameters.

For each model, this rebuilds the prior distributions analytically from
the model definition (using `preliz` for analytic PDF evaluation) and
overlays them with a kernel-density estimate of the posterior samples
drawn from the saved trace. This is the standard Bayesian-workflow
figure showing how much each prior was updated by the data.

Outputs (under each `output/models/<MODEL>/`):

- `prior_vs_posterior.png` / `.svg` — multi-panel figure (one panel per
  headline parameter).

With `--table`, writes the same comparison as numbers instead: each selected
model's rows in its own `prior_posterior_contraction.csv`, which its report
reads, and those rows together in `output/comparisons/prior_posterior_conflict.csv`.
"""

from __future__ import annotations

import os

import arviz as az
import dse_research_utils.plot.styles as plot_styles
import matplotlib.pyplot as plt
import numpy as np
import preliz as pz
from scipy import stats

from vocab_growth import environment as env
from vocab_growth.comparisons_provenance import (
    ComparisonOutputs,
    write_comparison_manifest,
)
from vocab_growth.fit_consumers import (
    add_allow_stale_argument,
    fit_errors,
    require_current_fit,
)
from vocab_growth.models.definitions import (
    MODEL_REGISTRY,
    BivariateModelDefinition,
    JointModelDefinition,
    KappaAnchorPriorParams,
    TrivariateModelDefinition,
    UnivariateModelDefinition,
    subject_scale_spec,
)

MODELS_DIR = env.models_output_dir()

#: Per-fit copy of the conflict rows, read by the report's contraction block.
PER_FIT_CONTRACTION_FILENAME = "prior_posterior_contraction.csv"

PRIOR_COLOUR = plot_styles.CHART_COLOURS[0]
POSTERIOR_COLOUR = plot_styles.CHART_COLOURS[2]

# Select models from the registry so new definitions join the audit.
MODEL_LABELS = {
    d.model_id: (f"{d.model_id}-{d.config_name}", d)
    for d in MODEL_REGISTRY.values()
}


def kappa_priors(kp, suffix: str = "") -> dict[str, pz.distributions.distributions.Continuous]:
    """Return the explicitly specified concentration priors.

    Derived ``a_kappa`` and ``b_kappa`` have induced priors under the two-anchor
    form, not the legacy Normal and HalfNormal priors. This builder plots the
    free anchor parameters instead of reconstructing those induced priors.
    """
    priors = {
        f"kappa_min{suffix}": pz.LogNormal(mu=kp.kappa_min_mu, sigma=kp.kappa_min_sigma)
    }
    if isinstance(kp, KappaAnchorPriorParams):
        priors[f"kappa_excess_young{suffix}"] = pz.LogNormal(
            mu=kp.excess_young_mu, sigma=kp.excess_young_sigma
        )
        priors[f"kappa_excess_old{suffix}"] = pz.LogNormal(
            mu=kp.excess_old_mu, sigma=kp.excess_old_sigma
        )
    else:
        priors[f"a_kappa{suffix}"] = pz.Normal(mu=kp.a_kappa_mu, sigma=kp.a_kappa_sigma)
        priors[f"b_kappa_mag{suffix}"] = pz.HalfNormal(sigma=kp.b_kappa_mag_sigma)
    return priors


def univariate_priors(d: UnivariateModelDefinition) -> dict[str, pz.distributions.distributions.Continuous]:
    priors = {
        "ell_unit": pz.Beta(alpha=d.ell_unit_alpha, beta=d.ell_unit_beta),
        "eta": pz.HalfNormal(sigma=d.eta_sigma),
        "p_slope_low": pz.Beta(alpha=d.p_slope_low_alpha, beta=d.p_slope_low_beta),
        "p_slope_hi": pz.Beta(alpha=d.p_slope_hi_alpha, beta=d.p_slope_hi_beta),
        **kappa_priors(d.kappa),
    }
    # Include the study scale when this definition has study effects.
    if getattr(d, "tau_study_sigma", None) is not None and getattr(
        d, "min_study_observations", None
    ) is not None:
        priors["tau"] = pz.HalfNormal(sigma=d.tau_study_sigma)
    partition = getattr(d, "subject_variance_partition", None)
    if partition is not None:
        # The budget and share induce the scale prior; no HalfNormal is specified.
        priors["v_total"] = pz.LogNormal(mu=partition.total_mu, sigma=partition.total_sigma)
        priors["subject_variance_share"] = pz.Beta(
            alpha=partition.share_alpha, beta=partition.share_beta
        )
    elif getattr(d, "use_subject_re", False):
        priors.update(subject_scale_priors(d.tau_subject_sigma, "tau_subject"))
    return priors


def subject_scale_priors(value, name: str) -> dict:
    """Return free scale priors for constant, A1 or affine child effects.

    A1's derived scale has an induced prior from its young anchor and log ratio.
    Use those free priors rather than the constant-scale HalfNormal family.
    """
    # Affine effects have separate intercept and slope scale priors.
    if getattr(value, "tau0_sigma", None) is not None:
        return {
            f"{name}_0": pz.HalfNormal(sigma=float(value.tau0_sigma)),
            f"{name}_1": pz.HalfNormal(sigma=float(value.tau1_sigma)),
        }
    spec = subject_scale_spec(value)
    if spec is None:
        return {name: pz.HalfNormal(sigma=value)}
    return {
        f"{name}_young": pz.HalfNormal(sigma=spec.young_sigma),
        f"log_{name}_ratio": pz.Normal(mu=0.0, sigma=spec.log_ratio_sigma),
    }


def bivariate_priors(d: BivariateModelDefinition) -> dict[str, pz.distributions.distributions.Continuous]:
    priors = {
        "ell_unit_u": pz.Beta(alpha=d.ell_unit_u_alpha, beta=d.ell_unit_u_beta),
        "eta_u": pz.HalfNormal(sigma=d.eta_u_sigma),
        "ell_unit_q": pz.Beta(alpha=d.ell_unit_q_alpha, beta=d.ell_unit_q_beta),
        "eta_q": pz.HalfNormal(sigma=d.eta_q_sigma),
        "p_slope_low_u": pz.Beta(alpha=d.p_slope_low_u_alpha, beta=d.p_slope_low_u_beta),
        "p_slope_hi_u": pz.Beta(alpha=d.p_slope_hi_u_alpha, beta=d.p_slope_hi_u_beta),
        "p_slope_low_q": pz.Beta(alpha=d.p_slope_low_q_alpha, beta=d.p_slope_low_q_beta),
        "p_slope_hi_q": pz.Beta(alpha=d.p_slope_hi_q_alpha, beta=d.p_slope_hi_q_beta),
        # Each outcome may use a different dispersion parameterisation.
        **kappa_priors(d.kappa_u, "_u"),
        **kappa_priors(d.kappa_s, "_s"),
    }
    if getattr(d, "tau_u_sigma", None) is not None:
        priors["tau_u"] = pz.HalfNormal(sigma=d.tau_u_sigma)
        priors["tau_q"] = pz.HalfNormal(sigma=d.tau_q_sigma)
    if getattr(d, "use_subject_re_u", False):
        priors.update(subject_scale_priors(d.tau_subj_u_sigma, "tau_subj_u"))
    if getattr(d, "use_subject_re_q", False):
        priors.update(subject_scale_priors(d.tau_subj_q_sigma, "tau_subj_q"))
    return priors


def signing_priors(d) -> dict[str, pz.distributions.distributions.Continuous]:
    """Add signing GP, three-anchor mean and concentration priors.

    Joint models also specify log association and Dirichlet concentration priors.
    """
    priors: dict = {
        "ell_unit_sign": pz.Beta(alpha=d.ell_unit_sign_alpha, beta=d.ell_unit_sign_beta),
        "eta_sign": pz.HalfNormal(sigma=d.eta_sign_sigma),
        "p_slope_low_sign": pz.Beta(
            alpha=d.p_slope_low_sign_alpha, beta=d.p_slope_low_sign_beta
        ),
        "p_slope_mid_sign": pz.Beta(
            alpha=d.p_slope_mid_sign_alpha, beta=d.p_slope_mid_sign_beta
        ),
        "p_slope_hi_sign": pz.Beta(
            alpha=d.p_slope_hi_sign_alpha, beta=d.p_slope_hi_sign_beta
        ),
        **kappa_priors(d.kappa_sign, "_sign"),
    }
    # VG15 only: the association and the concentration are given on the log scale,
    # and the trace stores `log_psi` / `log_conc` under those names.
    if getattr(d, "log_psi_sigma", None) is not None:
        priors["log_psi"] = pz.Normal(mu=d.log_psi_mu, sigma=d.log_psi_sigma)
    if getattr(d, "log_conc_sigma", None) is not None:
        priors["log_conc"] = pz.Normal(mu=d.log_conc_mu, sigma=d.log_conc_sigma)
    if getattr(d, "tau_sign_sigma", None) is not None:
        priors["tau_sign"] = pz.HalfNormal(sigma=d.tau_sign_sigma)
    if getattr(d, "use_subject_re_sign", False):
        priors["tau_subj_sign"] = pz.HalfNormal(sigma=d.tau_subj_sign_sigma)
    return priors


def model_priors(d) -> dict[str, pz.distributions.distributions.Continuous]:
    """Return the analytic prior families this overlay builder supports."""
    if isinstance(d, (TrivariateModelDefinition, JointModelDefinition)):
        # Both carry the full bivariate understood/spoken block plus a sign block.
        return {**bivariate_priors(d), **signing_priors(d)}
    if isinstance(d, BivariateModelDefinition):
        return bivariate_priors(d)
    return univariate_priors(d)


def _support_grid(prior, samples: np.ndarray) -> np.ndarray:
    """Reasonable x range covering both prior support and posterior mass."""
    posterior_lo = float(np.quantile(samples, 0.001))
    posterior_hi = float(np.quantile(samples, 0.999))
    # Prior support summary
    try:
        prior_lo = float(prior.ppf(1e-4))
        prior_hi = float(prior.ppf(1 - 1e-4))
    except Exception:
        prior_lo, prior_hi = posterior_lo, posterior_hi
    lo = min(prior_lo, posterior_lo)
    hi = max(prior_hi, posterior_hi)
    if not np.isfinite(lo):
        lo = posterior_lo
    if not np.isfinite(hi):
        hi = posterior_hi
    pad = 0.05 * (hi - lo) if hi > lo else 0.1
    return np.linspace(lo - pad, hi + pad, 400)


def _plot_panel(ax, name, prior, post_samples):
    grid = _support_grid(prior, post_samples)
    prior_pdf = prior.pdf(grid)
    kde = stats.gaussian_kde(post_samples)
    post_pdf = kde(grid)

    ax.fill_between(grid, prior_pdf, alpha=0.2,
                    color=PRIOR_COLOUR)
    ax.plot(grid, prior_pdf, color=PRIOR_COLOUR, lw=1.5, label="Prior")
    ax.fill_between(grid, post_pdf, alpha=0.3,
                    color=POSTERIOR_COLOUR)
    ax.plot(grid, post_pdf, color=POSTERIOR_COLOUR, lw=1.5,
            label="Posterior")
    ax.set_title(name)
    ax.set_yticks([])


def overlay_model(short: str, label: str,
                  definition, *, allow_stale: bool = False) -> None:
    trace_path = os.path.join(MODELS_DIR, label, "trace.nc")
    if not os.path.exists(trace_path):
        print(f"  {short}: trace not found — skipped")
        return
    # Overlaying a posterior on the *current* priors is only meaningful if the
    # posterior came from them, on the frame those priors were chosen for
    # (issue #266 finding 1). The conflict table below has checked the
    # definition since the sweep's first run; this path had not.
    require_current_fit(
        short.lower(), os.path.join(MODELS_DIR, label),
        consumer="prior_vs_posterior.py", allow_stale=allow_stale,
    )
    print(f"  {short}: loading trace …", flush=True)
    idata = az.from_netcdf(trace_path)
    post = idata.posterior

    priors = model_priors(definition)

    n = len(priors)
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols,
        figsize=(plot_styles.FIGSIZE_XL[0] * 1.2,
                 plot_styles.FIGSIZE_XL[1] * (nrows / 3.0 + 0.1)),
        constrained_layout=True,
    )
    axes_flat = list(axes.flat) if nrows * ncols > 1 else [axes]

    for ax, (name, prior) in zip(axes_flat, priors.items(), strict=False):
        if name not in post.data_vars:
            ax.set_visible(False)
            continue
        samples = post[name].values.reshape(-1)
        if not np.all(np.isfinite(samples)):
            samples = samples[np.isfinite(samples)]
        _plot_panel(ax, name, prior, samples)

    for ax in axes_flat[len(priors):]:
        ax.set_visible(False)

    axes_flat[0].legend(loc="upper right", frameon=True, fontsize=8)
    fig.suptitle(f"{short} — prior vs posterior", fontweight="bold")

    out_dir = os.path.join(MODELS_DIR, label)
    fig.savefig(os.path.join(out_dir, "prior_vs_posterior.png"))
    fig.savefig(os.path.join(out_dir, "prior_vs_posterior.svg"))
    plt.close(fig)
    print(f"  {short}: wrote prior_vs_posterior.{{png,svg}}")


CONFLICT_CDF = 0.95
"""Prior CDF at the posterior mean beyond which a parameter counts as pressing.

Two-sided: a posterior mean in either tail of the prior is the same finding. The
test was ``cdf >= CONFLICT_CDF`` alone until 2026-09-02, which saw a prior acting
as a ceiling but never one acting as a floor -- and VG14 is entirely the second
kind. Its data wants a far lower dispersion than the Down syndrome kappa prior
offers (``kappa_min_u`` posterior 2.74 against a prior median of 7.8, prior CDF
0.096; ``kappa_excess_young_u`` 8.7 against 84.8, CDF 0.011), five parameters
below CDF 0.14 and none of them flagged. ``report_cells`` had tested both tails
since it began rendering this table, so the console report and the page it feeds
disagreed."""
CONTRACTION_FLOOR = 0.05
"""Screen for little reduction in posterior spread; not a test of learning."""


def conflict_table(short: str, label: str, definition) -> list[dict]:
    """Prior-data conflict diagnostics for one model — review R3.

    Prior CDF at the posterior mean locates that mean within the prior.
    Contraction is ``1 - posterior sd / prior sd``. A tail mean or little
    contraction merits inspection of the full distributions and sensitivity to
    plausible priors. Neither establishes conflict or absence of learning.
    """

    trace_path = os.path.join(MODELS_DIR, label, "trace.nc")
    if not os.path.isfile(trace_path):
        return []
    # Check definition and prepared-frame compatibility before comparing priors.
    stale = fit_errors(short.lower(), os.path.join(MODELS_DIR, label))
    if stale:
        print(f"  {short}: SKIPPED — {'; '.join(stale)}")
        return []
    try:
        priors = model_priors(definition)
    except Exception as exc:  # a prior form this builder does not know yet
        print(f"  {short}: SKIPPED — prior builder failed ({type(exc).__name__}: {exc})")
        return []
    idata = az.from_netcdf(trace_path)
    rows = []
    for name, prior in priors.items():
        if name not in idata.posterior.data_vars:
            continue
        x = np.asarray(idata.posterior[name].values).reshape(-1)
        try:
            prior_sd = float(np.sqrt(prior.var()))
            cdf = float(prior.cdf(float(x.mean())))
        except Exception:
            continue
        contraction = 1.0 - float(x.std()) / prior_sd if prior_sd > 0 else float("nan")
        try:
            prior_median = float(prior.ppf(0.5))
        except Exception:
            prior_median = float("nan")
        flags = []
        if cdf >= CONFLICT_CDF or cdf <= 1.0 - CONFLICT_CDF:
            flags.append("tail-mean")
        if contraction <= CONTRACTION_FLOOR:
            flags.append("little-spread-reduction")
        rows.append(
            dict(
                model=short,
                parameter=name,
                posterior_mean=round(float(x.mean()), 4),
                posterior_sd=round(float(x.std()), 4),
                prior_median=round(prior_median, 4),
                prior_sd=round(prior_sd, 4),
                prior_cdf=round(cdf, 4),
                contraction=round(contraction, 4),
                flags="+".join(flags),
            )
        )
    # Store per-fit rows for the report contraction block.
    if rows:
        import csv

        fit_path = os.path.join(MODELS_DIR, label, PER_FIT_CONTRACTION_FILENAME)
        with open(fit_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def write_conflict_table(models: dict | None = None) -> None:
    import csv

    rows = []
    for short, (label, definition) in (models or MODEL_LABELS).items():
        rows.extend(conflict_table(short, label, definition))
    if not rows:
        print("No fitted traces found.")
        return
    out_dir = env.comparisons_output_dir()
    os.makedirs(out_dir, exist_ok=True)
    written = ComparisonOutputs(out_dir)
    path = os.path.join(out_dir, "prior_posterior_conflict.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Only the models whose conflict rows are actually in the table: a fit
    # skipped above as stale contributed nothing and must not be recorded as
    # though it had (issue #266 finding 1).
    scored = {r["model"] for r in rows}
    write_comparison_manifest(
        out_dir,
        script="prior_vs_posterior.py --table",
        contributing={
            label: os.path.join(MODELS_DIR, label)
            for short, (label, _) in (models or MODEL_LABELS).items()
            if short in scored
        },
        outputs=written.written(),
        arguments=sorted(scored),
    )
    flagged = [r for r in rows if r["flags"]]
    print(f"{len(rows)} parameters checked across {len(models or MODEL_LABELS)} models -> {path}")
    print(f"\n{len(flagged)} FLAGGED:\n")
    print(f"  {'model':7s} {'parameter':24s} {'post mean':>10s} {'priorCDF':>9s} {'contract':>9s}  flags")
    for r in sorted(flagged, key=lambda r: (-r["prior_cdf"], r["contraction"])):
        print(
            f"  {r['model']:7s} {r['parameter']:24s} {r['posterior_mean']:10.4f} "
            f"{r['prior_cdf']:9.3f} {r['contraction']:9.3f}  {r['flags']}"
        )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--table",
        action="store_true",
        help="Emit the prior-data conflict table (review R3) instead of the plots.",
    )
    parser.add_argument(
        "--model",
        action="append",
        default=None,
        metavar="MODEL",
        help=(
            "Restrict to one model key (repeatable, e.g. --model vg20 --model vg15). "
            "Each model's trace is loaded whole, so the default sweep over the registry "
            "is a large transient memory cost. With --table, each selected fit's own "
            "table is written, and the combined table in the comparisons directory "
            "is replaced by one holding only the selected models."
        ),
    )
    add_allow_stale_argument(parser)
    args = parser.parse_args()
    if args.table and args.allow_stale_fit:
        parser.error("--allow-stale-fit applies to the plots; --table always skips a stale fit")
    selected = MODEL_LABELS
    if args.model:
        wanted = {m.lower() for m in args.model}
        selected = {k: v for k, v in MODEL_LABELS.items() if k.lower() in wanted}
        missing = wanted - {k.lower() for k in selected}
        if missing:
            parser.error(f"unknown model key(s): {sorted(missing)}")
    if args.table:
        write_conflict_table(selected)
        return
    plot_styles.set_matplotlib_default_style()
    for short, (label, definition) in selected.items():
        overlay_model(short, label, definition, allow_stale=args.allow_stale_fit)


if __name__ == "__main__":
    main()
