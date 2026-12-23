# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Aggregate diagnostics into a single per-model summary CSV.

Reads:

- `output/models/<MODEL>/diagnostics.csv` (per-parameter ESS / R-hat)
- the per-model trace (for divergence count, sample_stats)
- `output/comparisons/loo_<MODEL>.csv` if present (LOO summary rows)

Writes:

- `output/comparisons/model_summary.csv` — one row per model with the
  headline diagnostic ranges, divergence counts and (if LOO has been
  computed) elpd_loo and Pareto-k tail counts.
"""

from __future__ import annotations

import os
from typing import Any

import arviz as az
import pandas as pd

from vocab_growth import environment as env
from vocab_growth.comparisons_provenance import (
    ComparisonOutputs,
    write_comparison_manifest,
)
from vocab_growth.fit_artifacts import FIT_MANIFEST_FILENAME
from vocab_growth.fit_consumers import fit_errors
from vocab_growth.models.definitions import MODEL_REGISTRY

# (registry key, short model id, output-folder label), derived from the registry
# so a newly added model is picked up automatically rather than requiring a
# second, hand-maintained list here.
MODELS = [
    (key, d.model_id, f"{d.model_id}-{d.config_name}")
    for key, d in MODEL_REGISTRY.items()
]

MODELS_DIR = env.models_output_dir()
COMPARE_DIR = env.comparisons_output_dir()


def _group_names(idata) -> set[str]:
    """The trace's group names, without the paths ArviZ 1.x prefixes them with.

    ``groups`` is a property on the ``DataTree`` ArviZ 1.x reads a trace into,
    and its entries are paths ("/sample_stats"); it was a method returning bare
    names before. Accept either, and strip the path — testing membership against
    the raw paths silently finds nothing, which here would report every model as
    having no divergences.
    """
    groups = idata.groups
    if callable(groups):  # pre-1.x readers
        groups = groups()
    return {str(name).rsplit("/", 1)[-1] for name in groups}


def trace_divergences(trace_path: str) -> int | None:
    if not os.path.exists(trace_path):
        return None
    idata = az.from_netcdf(trace_path)
    if "sample_stats" not in _group_names(idata):
        return None
    diverging = idata.sample_stats.get("diverging")
    if diverging is None:
        return 0
    return int(diverging.values.sum())


def per_model_summary(key: str, short: str, label: str) -> dict[str, Any]:
    model_dir = os.path.join(MODELS_DIR, label)
    diag_path = os.path.join(model_dir, "diagnostics.csv")
    if not os.path.exists(diag_path):
        return {"model": short, "label": label, "note": "missing diagnostics"}

    diag = pd.read_csv(diag_path, index_col=0)
    ess_min = float(diag["ess_bulk"].min())
    ess_max = float(diag["ess_bulk"].max())
    ess_tail_min = float(diag["ess_tail"].min())
    rhat_max = float(diag["r_hat"].max())

    divergences = trace_divergences(os.path.join(model_dir, "trace.nc"))

    # This table is a summary *of a set of fits*, so a fit that no longer
    # matches the registered definition or the current frame is reported in the
    # row rather than excluded: a row saying so is the finding (issue #266
    # finding 1). Every other consumer refuses; here refusing would drop the
    # only place the staleness would have been visible side by side.
    stale = fit_errors(key, model_dir)
    summary = {
        "model": short,
        "label": label,
        "fit_current": not stale,
        "fit_stale_reason": "; ".join(stale),
        "n_parameters_reported": int(len(diag)),
        "ess_bulk_min": ess_min,
        "ess_bulk_max": ess_max,
        "ess_tail_min": ess_tail_min,
        "rhat_max": rhat_max,
        "divergences": divergences,
    }

    loo_path = os.path.join(COMPARE_DIR, f"loo_{short}.csv")
    if os.path.exists(loo_path):
        loo = pd.read_csv(loo_path)
        # Univariate single-row, or bivariate multi-row → take y_joint or y_obs
        target = (
            loo[loo["label"] == "y_joint"]
            if "y_joint" in loo["label"].values
            else loo[loo["label"] == "y_obs"]
        )
        if not target.empty:
            row = target.iloc[0]
            summary["elpd_loo"] = float(row["elpd_loo"])
            summary["elpd_loo_se"] = float(row["se"])
            summary["pareto_k_gt_0.7"] = int(row["pareto_k_gt_0.7"])
            for column in ("pareto_k_nonfinite", "pareto_k_unusable"):
                # Legacy tables cannot establish how many diagnostics were missing.
                summary[column] = int(row[column]) if pd.notna(row.get(column)) else None
            summary["n_loo_obs"] = int(row["n_observations"])

    return summary


def main() -> None:
    os.makedirs(COMPARE_DIR, exist_ok=True)
    written = ComparisonOutputs(COMPARE_DIR)

    rows = [per_model_summary(key, short, label) for key, short, label in MODELS]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(COMPARE_DIR, "model_summary.csv"), index=False)
    # Unlike the other comparison writers this one deliberately summarises stale
    # fits too (the ``fit_current`` column above is the point), so the manifest
    # records every fit that has one rather than only the current ones.
    write_comparison_manifest(
        COMPARE_DIR,
        script="aggregate_summary.py",
        contributing={
            label: os.path.join(MODELS_DIR, label)
            for _, _, label in MODELS
            if os.path.isfile(
                os.path.join(MODELS_DIR, label, FIT_MANIFEST_FILENAME)
            )
        },
        outputs=written.written(),
    )
    print(df.to_string(index=False))
    print(f"\nWrote: {os.path.join(COMPARE_DIR, 'model_summary.csv')}")


if __name__ == "__main__":
    main()
