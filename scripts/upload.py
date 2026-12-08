# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Upload model output to Azure Blob Storage.
"""

import argparse
import os
from dataclasses import asdict

import dse_research_utils.statistics.models.sampling as sampling
from rich import print

from vocab_growth import environment as local_env
from vocab_growth.analysis_frames import expected_analysis_frame_hash
from vocab_growth.fit_artifacts import (
    fit_validation_kwargs,
    source_data_hash,
)
from vocab_growth.models.definitions import MODEL_REGISTRY
from vocab_growth.storage import upload_to_blob_storage, validate_fit_for_upload

# Registry-derived so a newly added model is uploadable without editing this
# file (key -> (model_id, config_name), matching every model's output folder
# naming "{model_id}-{config_name}").
MODEL_CONFIGS = {
    key: (d.model_id, d.config_name) for key, d in MODEL_REGISTRY.items()
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Upload model output to Azure Blob Storage."
    )
    parser.add_argument(
        "model",
        type=str.lower,
        help="Registered model key or 'all'.",
    )
    parser.add_argument(
        "--include-traces",
        action="store_true",
        help="Include trace files (.nc) in the upload (excluded by default).",
    )
    parser.add_argument(
        "--config",
        default="rep",
        help="Expected reporting sampling configuration (default: rep).",
    )
    parser.add_argument(
        "--allow-caveats",
        action="store_true",
        help=(
            "Publish a reporting-quality fit that cleared the hard convergence "
            "tier but carries soft-tier caveats (divergences, energy BFMI < 0.3). "
            "Every other publication check still applies. Use only when the "
            "model report being published shows those caveats."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=(
            "Root directory to upload model output from (overrides "
            "$DSE_VOCAB_GROWTH_OUTPUT_DIR; default: <repo>/output)."
        ),
    )

    args = parser.parse_args()

    local_env.set_output_root(args.output_dir)
    print(f"[output] uploading from {local_env.output_root()}")

    if args.model == "all":
        to_upload = list(MODEL_CONFIGS.items())
    elif args.model in MODEL_CONFIGS:
        to_upload = [(args.model, MODEL_CONFIGS[args.model])]
    else:
        print(f"[bold red]Unknown model: {args.model}[/bold red]")
        exit(1)

    expected_sampling = sampling.get_sampling_configuration(args.config)
    current_source_hash = source_data_hash(local_env.DATA_DIR)
    upload_plan = []
    for model_id, (model_name, config_name) in to_upload:
        model_label = f"{model_name}-{config_name}"
        output_dir = os.path.join(local_env.models_output_dir(), model_label)

        if not os.path.isdir(output_dir):
            print(
                f"[bold red]Output directory not found for {model_id}: {output_dir}[/bold red]"
            )
            print("Run fit_model.py first to generate model output.")
            exit(1)

        definition = MODEL_REGISTRY[model_id]
        validation_kwargs = fit_validation_kwargs(
            "publish-with-caveats" if args.allow_caveats else "publish",
            expected_definition=definition,
            expected_sampling_config_name=args.config,
            expected_sampling_parameters=asdict(expected_sampling),
            current_source_data_hash=current_source_hash,
            current_analysis_frame_hash=expected_analysis_frame_hash(
                model_id, definition
            ),
        )
        validated_output = validate_fit_for_upload(output_dir, validation_kwargs)
        upload_plan.append((validated_output, model_label))

    for validated_output, model_label in upload_plan:
        upload_to_blob_storage(
            validated_output,
            model_label,
            include_traces=args.include_traces,
        )
