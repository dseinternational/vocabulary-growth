# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reuse model renders only when report inputs and generated assets still match."""

from __future__ import annotations

import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from vocab_growth import environment as env
from vocab_growth.workflow_cache import file_hashes, runtime_identity

RENDER_CHECKPOINT = ".render-checkpoint.json"
REPORT_SUFFIXES = {
    ".qmd",
    ".yml",
    ".yaml",
    ".css",
    ".scss",
    ".tex",
    ".bib",
    ".csl",
    ".docx",
}

# Where a model page's shared cells (`report_cells`) look for comparison artefacts,
# relative to the directory the page renders in, and the subdirectories holding
# the recovery and robustness tables pages read.
PAGE_COMPARISON_BASES = ("../../comparisons", "comparisons", "../comparisons")
PAGE_COMPARISON_SUBDIRS = ("recovery", "sensitivity")


def page_comparison_inputs(output_dir: str, model_id: str | None) -> list[Path]:
    """The recovery and robustness files a model page may read when rendered.

    These are written after the fit, in a campaign days later, so a render
    checkpoint that ignored them would keep serving a page rendered before they
    existed, with tables that say no comparison is available. A new, changed or
    removed file therefore changes the checkpoint's inputs. Files are matched on
    the model key as a whole token, so VG26 follows `recovery_vg26_r01.csv` and
    `vg26-single-admin.csv` but not another model's files.
    """
    if not model_id:
        return []
    token = re.compile(rf"(?<![a-z0-9]){re.escape(model_id.lower())}(?![0-9])")
    output = Path(output_dir)
    found = []
    for base in PAGE_COMPARISON_BASES:
        for subdir in PAGE_COMPARISON_SUBDIRS:
            directory = output / base / subdir
            if directory.is_dir():
                found.extend(
                    p for p in directory.iterdir()
                    if p.is_file() and token.search(p.name.lower())
                )
    return found


def render_inputs(output_dir: str, model_id: str | None) -> dict:
    output = Path(output_dir)
    sources = [
        p
        for p in Path(env.DOCS_DIR).rglob("*")
        if p.is_file()
        and p.suffix in REPORT_SUFFIXES
        and not {"_freeze", ".quarto"}.intersection(p.parts)
    ]
    inputs = [
        p
        for p in output.iterdir()
        if p.is_file()
        and p.name != RENDER_CHECKPOINT
        and p.suffix in {".qmd", ".csv", ".png", ".svg", ".json"}
    ]
    sources.append(Path(env.ROOT_DIR) / "scripts/fit_model.py")
    trace = output / "trace.nc"
    return {
        "model": model_id,
        "files": file_hashes(sources + inputs + page_comparison_inputs(output_dir, model_id)),
        "runtime": runtime_identity(),
        "trace": {"size": trace.stat().st_size, "modified": trace.stat().st_mtime_ns}
        if trace.exists()
        else None,
        "quarto": subprocess.check_output(["quarto", "--version"], text=True).strip(),
        "date": datetime.now(UTC).date().isoformat(),
    }


def render_outputs(output_dir: str) -> list[Path]:
    output = Path(output_dir)
    paths = [output / "index.html"]
    for name in ("index_files", "site_libs"):
        paths.extend(p for p in (output / name).rglob("*") if p.is_file())
    return paths
