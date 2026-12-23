# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate a fit's publication artefacts from a trace that already exists.

The convergence gate fails closed, and it stops the pipeline at *diagnostics* --
before posterior-predictive sampling, the summary tables, the plots and the
report. So a fit that fails the gate leaves a complete trace behind in
``output/failed/`` with none of the artefacts that would let it be read.

That is the right default. This is the escape hatch for the case where the
failure has since been accepted as a registered
:class:`~vocab_growth.fit_artifacts.ConvergenceException`: rather than spend
another five hours re-sampling a posterior that is already on disk, re-run the
pipeline with the *sampling* stage replaced by a loader for the retained trace.

    python scripts/resume_from_trace.py vg11 output/failed/VG11-...-20260814T210639Z

Everything else runs unchanged -- the same build, the same gate, the same
summary, plot and report code -- so the artefacts are the ones the pipeline
would have produced had the gate let it through. The gate still runs, and still
closes unless an exception covers the failure; this script cannot bypass it.

**What it does not do.** It does not re-sample, so it cannot fix a convergence
problem, and it is not a way to avoid a refit that is actually needed. The
resumed fit records its provenance in ``fit_manifest.json`` under
``artefacts.resumed_from``, so a reader can always tell that its trace predates
its summaries.

Guards, all fail-closed, because a trace and a model that disagree would produce
silently wrong summaries rather than an error:

* the retained manifest's model definition must equal the current registered one;
* its exact prepared-frame hash must equal the one the current loader produces;
* its raw-data fingerprint must equal the current one, unless the frame hash
  vouches for it -- the same excuse ``validate_fit_output`` applies, for the same
  reason: the fingerprint covers every CSV in ``data/`` while a model reads the
  raw data only through its own prepared frame;
* its sampling configuration name must equal the one being resumed under;
* its implementation signature must match, unless a reviewed code-only change
  is accepted with ``--allow-implementation-change REASON``. Missing evidence
  or changed numerical packages cannot be excused by this option;
* the retained trace must have been saved in full;
* the trace's free variables and their dimensions must match the rebuilt model's.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from multiprocessing import freeze_support
from pathlib import Path

import dse_research_utils.environment.setup as setup
import dse_research_utils.statistics.models.sampling as sampling
import xarray as xr

from vocab_growth import environment as env
from vocab_growth.analysis_frames import expected_analysis_frame_hash
from vocab_growth.fit_artifacts import (
    FIT_MANIFEST_FILENAME,
    FitValidationError,
    require_full_trace,
    source_data_hash,
)
from vocab_growth.models.catalogue import engine_for
from vocab_growth.models.common import run_fit_pipeline
from vocab_growth.models.definitions import MODEL_REGISTRY
from vocab_growth.models.fit_identity import definition_differences
from vocab_growth.models.implementation_identity import (
    describe_difference,
    implementation_signature,
    matches,
)
from vocab_growth.reporting import console, key_value_table

SAMPLING_STAGE_NAME = "Posterior sampling"
TRACE_FILENAME = "trace.nc"


def _stages_for(model_key: str, definition):
    """Build the same stages the registered engine uses for a fresh fit."""
    return engine_for(model_key).resolve("stages")(definition)


def _verify(retained_dir: str, model_key: str, definition, config: str, *, implementation_change_reason: str | None = None) -> dict:
    """Fail closed unless the retained fit is the one we are about to resume."""
    manifest_path = os.path.join(retained_dir, FIT_MANIFEST_FILENAME)
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"No {FIT_MANIFEST_FILENAME} in {retained_dir}.")
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)

    recorded = manifest.get("model", {}).get("definition")
    if definition_differences(recorded, definition):
        raise ValueError(
            "The retained fit's model definition differs from the current "
            "registered definition; resuming would summarise one model's trace "
            "under another model's specification."
        )
    recorded_config = manifest.get("sampling", {}).get("configuration_name")
    if recorded_config != config:
        raise ValueError(
            f"The retained fit used sampling configuration {recorded_config!r}, "
            f"not {config!r}."
        )
    recorded_implementation = manifest.get("model", {}).get("implementation")
    current_implementation = implementation_signature()
    if not matches(recorded_implementation, current_implementation):
        code_only = (
            isinstance(recorded_implementation, dict)
            and bool(recorded_implementation.get("sha256"))
            and bool(recorded_implementation.get("sources"))
            and recorded_implementation.get("packages") == current_implementation["packages"]
        )
        if not (code_only and implementation_change_reason and implementation_change_reason.strip()):
            raise ValueError(
                "The retained implementation signature is missing or incompatible: "
                + describe_difference(recorded_implementation, current_implementation)
                + "; refit, or review a code-only change and record why it preserves "
                "the sampled model with --allow-implementation-change REASON."
            )
    parameters = manifest.get("sampling", {}).get("parameters")
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("The retained fit records no sampling parameters; refit.")
    sampling.SamplingConfiguration(**parameters)
    # The raw fingerprint cannot see a loader-rule change -- masking and
    # exclusion rules run in Python after the CSVs are read -- so on its own it
    # would let this script summarise an old posterior under new rules, which is
    # the defect #266 finding 1 named for this script. The exact frame hash is
    # the check that sees it, and the two are combined exactly as
    # ``validate_fit_output`` combines them, deliberately: a frame that still
    # rebuilds identically vouches for the fit against churn in CSVs the model
    # never reads, and a manifest that records no frame hash cannot vouch for
    # anything, so the fingerprint stays a hard gate there.
    recorded_frame = manifest.get("data", {}).get("analysis_frame_hash")
    current_frame = expected_analysis_frame_hash(model_key, definition)
    frame_vouches = recorded_frame == current_frame

    recorded_hash = manifest.get("data", {}).get("source_data_hash")
    current_hash = source_data_hash(env.DATA_DIR)
    if recorded_hash != current_hash and not frame_vouches:
        raise ValueError(
            "The raw data has changed since the retained fit; its trace no "
            "longer corresponds to the data the summaries would describe."
        )
    if not frame_vouches:
        raise ValueError(
            "The prepared analysis frame differs from the one used for the "
            "retained fit: the loader's rules or ordering changed since it was "
            "fitted, so its trace no longer corresponds to the data the "
            "summaries would describe."
            if recorded_frame is not None
            else "The retained fit records no prepared-frame hash, so it cannot "
            "be shown to correspond to the current loader's output; refit "
            "rather than resuming from it."
        )
    return manifest


@contextmanager
def _snapshot(retained_dir, model_key, definition, config, *, implementation_change_reason=None):
    """Keep the verified trace at a stable path until all lazy readers finish."""
    source = Path(retained_dir)
    source_manifest = source / FIT_MANIFEST_FILENAME
    source_trace = source / TRACE_FILENAME
    root = Path(env.output_root())
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".resume-", dir=root) as temporary:
        snapshot = Path(temporary)
        pinned = snapshot / TRACE_FILENAME
        with source_trace.open("rb") as handle:
            original = os.fstat(handle.fileno())
            raw_manifest = source_manifest.read_bytes()
            (snapshot / FIT_MANIFEST_FILENAME).write_bytes(raw_manifest)
            manifest = _verify(
                temporary, model_key, definition, config,
                implementation_change_reason=implementation_change_reason,
            )
            require_full_trace(temporary, purpose=f"Resuming {source}")
            try:
                os.link(source_trace, pinned)
            except OSError:
                # The source can be read-only or on a different volume.
                with pinned.open("xb") as destination:
                    shutil.copyfileobj(handle, destination)
            else:
                if not os.path.samestat(original, pinned.stat()):
                    raise ValueError("The retained trace changed while preparing to resume.")
            current = source_trace.stat()
            if (
                source_manifest.read_bytes() != raw_manifest
                or not os.path.samestat(original, current)
                or original.st_size != current.st_size
                or original.st_mtime_ns != current.st_mtime_ns
            ):
                raise ValueError("The retained fit changed while preparing to resume.")

        with xr.open_datatree(pinned) as trace:
            yield manifest, trace


def _loader_stage(trace, retained_dir, retained_manifest, *, implementation_change_reason=None):
    """Replace posterior sampling with the verified trace and check the rebuilt model."""

    def load_retained_trace(context) -> None:
        console.print(f"[dim]Using retained trace from {retained_dir}[/dim]")
        posterior = trace["posterior"].to_dataset()

        # The trace and the freshly-built model must agree on every sampled
        # variable and every dimension. A mismatch means the design moved
        # underneath the samples -- different rows, children or studies -- and
        # every summary computed from it would be quietly wrong.
        expected = {rv.name for rv in context.model.free_RVs}
        missing = expected - set(posterior.data_vars)
        if missing:
            raise ValueError(
                f"The retained trace is missing sampled variable(s) "
                f"{sorted(missing)[:5]}; it was not produced by this model."
            )
        for dim, size in context.model.coords.items():
            if dim in posterior.sizes and size is not None:
                if posterior.sizes[dim] != len(size):
                    raise ValueError(
                        f"Dimension {dim!r} is {posterior.sizes[dim]} in the "
                        f"retained trace and {len(size)} in the rebuilt model."
                    )
        context.set_trace(trace)
        context.sampling = sampling.SamplingConfiguration(
            **retained_manifest["sampling"]["parameters"]
        )
        # The pipeline wrote a fresh manifest before loading this trace.
        # Keep current code/runtime for the regenerated artefacts, and retain
        # the original trace's settings and full sampling provenance.
        from vocab_growth.fit_artifacts import (
            read_json,
            without_local_package_origins,
            write_json_atomic,
        )

        path = os.path.join(context.reporting.output_dir, FIT_MANIFEST_FILENAME)
        current = read_json(path)
        current["sampling"] = retained_manifest["sampling"]
        current.setdefault("artefacts", {})["retained_sampling_manifest"] = without_local_package_origins(
            retained_manifest
        )
        current["artefacts"]["resumed_from"] = {
            # The directory name alone: reports publish this manifest.
            "retained_dir": os.path.basename(os.path.abspath(retained_dir)),
            "retained_fit_created_at_utc": retained_manifest.get("created_at_utc"),
            "note": "Posterior samples were loaded from the retained trace.",
        }
        if implementation_change_reason:
            recorded = retained_manifest.get("model", {}).get("implementation")
            current["artefacts"]["implementation_change_review"] = {
                "reason": implementation_change_reason.strip(), "retained": recorded,
                "current": current.get("model", {}).get("implementation"),
                "difference": describe_difference(recorded, implementation_signature()),
            }
        write_json_atomic(path, current)

    return load_retained_trace


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Registered model key, e.g. vg11.")
    parser.add_argument("retained_dir", help="Directory holding the retained trace.")
    parser.add_argument("--config", default="rep")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--allow-implementation-change", metavar="REASON",
                        help="After reviewing a code-only change, record why the sampled model is unchanged.")
    args = parser.parse_args()

    env.set_output_root(args.output_dir)
    setup.init_script()

    if args.model not in MODEL_REGISTRY:
        console.print(f"[bold red]Unknown model {args.model!r}.[/bold red]")
        return 1
    definition = MODEL_REGISTRY[args.model]
    stages = _stages_for(args.model, definition)
    names = [name for name, _ in stages]
    if SAMPLING_STAGE_NAME not in names:
        console.print(f"[bold red]No {SAMPLING_STAGE_NAME!r} stage to replace; found {names}.[/bold red]")
        return 1

    reason = args.allow_implementation_change
    with ExitStack() as stack:
        try:
            manifest, trace = stack.enter_context(_snapshot(
                args.retained_dir, args.model, definition, args.config,
                implementation_change_reason=reason,
            ))
        except (OSError, ValueError, FitValidationError) as exc:
            console.print(f"[bold red]{exc}[/bold red]")
            return 1
        key_value_table(
            "Resume from retained trace",
            [
                ("Model", f"{definition.model_id} ({args.model})"),
                ("Retained fit", args.retained_dir),
                ("Fitted at", manifest.get("created_at_utc", "unknown")),
                ("Sampling config", args.config),
                ("Output root", env.output_root()),
            ],
        )
        stages[names.index(SAMPLING_STAGE_NAME)] = (
            f"{SAMPLING_STAGE_NAME} (loaded from retained trace)",
            _loader_stage(trace, args.retained_dir, manifest, implementation_change_reason=reason),
        )
        run_fit_pipeline(args.config, definition, stages=stages)

    return 0


if __name__ == "__main__":
    freeze_support()
    sys.exit(main())
