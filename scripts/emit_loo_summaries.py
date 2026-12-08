#!/usr/bin/env python
# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Rebuild leave-one-out summary tables from stored log likelihoods.

Use the same helpers and outcome exclusions as the fit engines. The calculation
requires the stored ``log_likelihood`` group and estimates relative efficiency
from posterior draws. Traces saved at ``minimal`` cannot supply the likelihoods.
Cross-lag outcomes whose later predictors contain held-out counts are excluded.

Usage::

    python scripts/emit_loo_summaries.py <model_id> [<model_id> ...]
    python scripts/emit_loo_summaries.py all
"""

import argparse
import os
import sys

import arviz as az

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vocab_growth import environment as env  # noqa: E402
from vocab_growth.administration_loo import (  # noqa: E402
    ADMINISTRATION_LABEL,
    ADMINISTRATION_VAR,
    BIVARIATE_FACTORS,
    JOINT_FACTORS,
    TRIVARIATE_FACTORS,
    attach_administration_log_likelihood,
)
from vocab_growth.fit_artifacts import fit_write_lock  # noqa: E402
from vocab_growth.fit_consumers import (  # noqa: E402
    add_allow_stale_argument,
    require_current_fit,
)
from vocab_growth.loo_policy import suppressed_outcomes  # noqa: E402
from vocab_growth.loo_reff import reff_or_default  # noqa: E402
from vocab_growth.models.common import (  # noqa: E402
    LOO_SUMMARY_FILENAME,
    emit_loo_summary,
    loo_dropping_degenerate,
)
from vocab_growth.models.definitions import MODEL_REGISTRY, ModelType  # noqa: E402
from vocab_growth.reporting import heading  # noqa: E402

# The labels the engines pass as ``loo_var_names``, keyed by the log-likelihood
# variable. Kept identical to the engines so a backfilled table and a refitted
# one carry the same rows under the same names.
OUTCOME_LABELS = {
    "y_u_obs": "words understood",
    "y_s_obs": "words spoken",
    "y_sign_obs": "words signed",
    ADMINISTRATION_VAR: ADMINISTRATION_LABEL,
    "y_obs": "all",
}

# Composition factors enter the combined administration score. The engines
# do not report them as separate outcomes.
FACTORS_BY_TYPE = {
    ModelType.BIVARIATE: BIVARIATE_FACTORS,
    ModelType.TRIVARIATE: TRIVARIATE_FACTORS,
    ModelType.JOINT: JOINT_FACTORS,
}


def model_directories(output_root: str) -> dict[str, str]:
    """Find canonical fit directories by their registered names."""
    models_dir = os.path.join(output_root, "models")
    directories = {key: os.path.join(models_dir, f"{d.model_id}-{d.config_name}")
                   for key, d in MODEL_REGISTRY.items()}
    return {key: path for key, path in directories.items() if os.path.isdir(path)}


def emit_for(model_id: str, directory: str, *, allow_stale: bool = False) -> bool:
    with fit_write_lock(directory):
        return _emit_for_locked(model_id, directory, allow_stale=allow_stale)


def _emit_for_locked(model_id: str, directory: str, *, allow_stale: bool) -> bool:
    trace_path = os.path.join(directory, "trace.nc")
    if not os.path.isfile(trace_path):
        print(f"  {model_id}: no trace.nc — skipped")
        return False

    # ``loo_<MODEL>.csv`` is a published comparison table, so the fit behind it
    # is checked against the registered definition and the frame today's loader
    # rules produce (issue #266 finding 1).
    require_current_fit(
        model_id,
        directory,
        consumer="emit_loo_summaries.py",
        allow_stale=allow_stale,
    )
    idata = az.from_netcdf(trace_path)
    # ArviZ 1.x returns an xarray DataTree whose ``groups`` is a tuple of paths
    # ("/log_likelihood"), not a method returning bare names as in 0.x.
    if "log_likelihood" not in idata:
        print(
            f"  {model_id}: trace has no log_likelihood group (persistence tier "
            "'minimal') — refit to produce a LOO summary"
        )
        return False

    suppressed = suppressed_outcomes(model_id)
    definition = MODEL_REGISTRY[model_id.lower()]
    factors = FACTORS_BY_TYPE.get(definition.model_type)
    labels = OUTCOME_LABELS.copy()
    if suppressed:
        labels.pop(ADMINISTRATION_VAR)
        history = "the child's observed sign" if getattr(definition, "use_sign_cross_lag", False) else "observed understood"
        labels["y_s_obs"] = f"words spoken (conditional on {history} history)"
    elif factors and not attach_administration_log_likelihood(idata, factors):
        print(f"  {model_id}: missing likelihood factors or masks for the administration score")
    if suppressed:
        print(
            f"  {model_id}: not scoring {', '.join(sorted(suppressed))} — the "
            "cross-lag predictor embeds those counts in later rows, so a "
            "pointwise hold-out still conditions on the held-out outcome "
            "(issue #242). Its engine suppresses them too."
        )
    loo_by_label: dict = {}
    dropped_by_label: dict[str, int] = {}

    reff = reff_or_default(idata, label=model_id)
    for var_name, label in labels.items():
        if var_name not in idata.log_likelihood.data_vars or var_name in suppressed:
            continue
        loo, dropped = loo_dropping_degenerate(idata, var_name=var_name, reff=reff)
        loo_by_label[label] = loo
        dropped_by_label[label] = dropped

    if not loo_by_label:
        print(f"  {model_id}: no usable log-likelihood variables — skipped")
        return False

    frame = emit_loo_summary(loo_by_label, dropped_by_label, directory, reff=reff)
    rows = ", ".join(
        f"{r.outcome} elpd {r.elpd_loo:,.1f} (SE {r.se:.1f})"
        for r in frame.itertuples()
    )
    print(f"  {model_id}: wrote {LOO_SUMMARY_FILENAME} — {rows}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", help="model ids, or 'all'")
    parser.add_argument("--output-dir", default=None)
    add_allow_stale_argument(parser)
    args = parser.parse_args()

    output_root = args.output_dir or env.output_root()
    directories = model_directories(output_root)

    requested = (
        sorted(directories) if args.models == ["all"] else [m.lower() for m in args.models]
    )
    heading("LOO summaries", style="bold cyan")
    written = 0
    for model_id in requested:
        if model_id not in directories:
            print(f"  {model_id}: no model-of-record output found — skipped")
            continue
        if emit_for(
            model_id, directories[model_id], allow_stale=args.allow_stale_fit
        ):
            written += 1
    print(f"\n{written}/{len(requested)} model(s) updated.")


if __name__ == "__main__":
    main()
