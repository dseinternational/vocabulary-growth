# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Apply a trace-persistence tier to a fit already stored at ``full``.

Reuse the persistence policy in :mod:`vocab_growth.fit_artifacts` and record
omissions in the fit manifest. The replacement trace is checked before it
replaces the original.

``compact`` retains free parameters, sample statistics, log likelihood and
posterior predictive draws. It drops scaled random effects and any legacy
observation-sized posterior deterministics. Current fits omit those observation
arrays at every tier. ``minimal`` also drops observation-sized log likelihood
and posterior predictive entries.

Plot regeneration, leave-one-subject-out comparison and parameter-recovery
scoring require ``full`` and refuse compacted fits. Check downstream needs
before compacting; the recovery headline set is VG20, VG12 and VG15.

Usage::

    python scripts/compact_traces.py --dry-run
    python scripts/compact_traces.py VG03-age-spoken-td --tier compact

See ``notes/202608081445-trace-persistence-tiers.md``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from contextlib import ExitStack, nullcontext
from pathlib import Path

import psutil

from vocab_growth import environment as env
from vocab_growth.fit_artifacts import (
    FIT_MANIFEST_FILENAME,
    TRACE_FILENAME,
    FitValidationError,
    TracePersistence,
    _filtered_trace,
    fit_write_lock,
    plan_trace_persistence,
    promote_staged_fit,
    read_json,
    write_json_atomic,
)
from vocab_growth.reporting import console, dataframe_table

STAGING_DIRNAME = ".staging"


def _gib(path: str | Path) -> float:
    return os.path.getsize(path) / 1024**3


def _model_dirs(root: str, names: list[str]) -> list[str]:
    models = os.path.join(root, "models")
    if names:
        return [os.path.join(models, name) for name in names]
    found = [
        os.path.join(models, name)
        for name in os.listdir(models)
        if os.path.isfile(os.path.join(models, name, TRACE_FILENAME))
    ]
    # Rewrite smaller traces first to free space for larger replacements.
    # Each replacement must fit beside its original.
    return sorted(found, key=lambda d: os.path.getsize(os.path.join(d, TRACE_FILENAME)))


def _is_live(staging_entry: str) -> bool:
    """Return whether a staging entry may belong to a live process.

    Names end in ``-<timestamp>-<pid>-<hash>``. Stale directories can remain after a
    failed fit, so their presence alone does not prove a fit is running. Treat an
    unreadable name or failed probe as live and refuse the rewrite.

    Use ``psutil.pid_exists``. On Windows, ``os.kill(pid, 0)`` can terminate the
    process rather than check whether it exists.
    """
    parts = staging_entry.rsplit("-", 3)
    if len(parts) < 4 or not parts[2].isdigit():
        return True
    try:
        return psutil.pid_exists(int(parts[2]))
    except Exception:
        return True


def compact_one(directory: str, tier: TracePersistence, *, dry_run: bool) -> dict:
    """Stage a reduced trace and its manifest, then promote them together."""
    import xarray as xr

    fit = Path(directory)
    path = fit / TRACE_FILENAME
    with nullcontext() if dry_run else fit_write_lock(directory):
        manifest = read_json(fit / FIT_MANIFEST_FILENAME)
        if not manifest:
            raise FitValidationError(f"{FIT_MANIFEST_FILENAME} is empty.")
        artefacts = manifest.setdefault("artefacts", {})
        record = artefacts.get("trace", {})
        sampled = record.get("sampled_parameters", [])
        if not isinstance(sampled, list) or any(not isinstance(name, str) for name in sampled):
            raise FitValidationError("The manifest must list sampled parameters by name.")
        existing = record.get("persistence", "full")
        row = {"model": fit.name, "GiB before": round(_gib(path), 2),
               "GiB after": None, "dropped": 0, "status": ""}
        if existing != TracePersistence.FULL.value:
            row["status"] = f"skipped (already {existing})"
            return row

        with ExitStack() as staging:
            with xr.open_datatree(path) as trace:
                plan = plan_trace_persistence(trace, tier, sampled_parameters=sampled)
                if not plan:
                    row["status"] = "skipped (nothing droppable)"
                    return row
                row["dropped"] = sum(map(len, plan.values()))
                if dry_run:
                    row["status"] = "would rewrite"
                    return row

                # The trace and manifest must move together. Keep the staging
                # directory off the upload path and on the fit's filesystem.
                tmp = staging.enter_context(tempfile.TemporaryDirectory(prefix=".compact-", dir=fit.parent.parent))
                staged = Path(tmp) / "fit"
                shutil.copytree(
                    fit, staged, symlinks=True,
                    ignore=lambda src, names: {TRACE_FILENAME} if Path(src) == fit else set(),
                )
                filtered = _filtered_trace(trace, plan)
                filtered.to_netcdf(staged / TRACE_FILENAME)
                with xr.open_datatree(staged / TRACE_FILENAME) as rewritten:
                    for group in trace.groups:
                        expected = set(trace[group].data_vars) - set(plan.get(group.strip("/"), ()))
                        if set(rewritten[group].data_vars) != expected:
                            raise RuntimeError(f"{fit.name}: variables differ after rewriting {group}.")

            artefacts["trace"] = {
                **record,
                "persistence": tier.value,
                "dropped": plan,
                "dropped_count": row["dropped"],
                "applied_after_fit_by": "scripts/compact_traces.py",
            }
            write_json_atomic(str(staged / FIT_MANIFEST_FILENAME), manifest)
            row["GiB after"] = round(_gib(staged / TRACE_FILENAME), 2)
            promote_staged_fit(str(staged), directory)
        row["status"] = "rewritten"
        return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="Output directory names (default: all).")
    parser.add_argument(
        "--tier",
        choices=[t.value for t in TracePersistence if t is not TracePersistence.FULL],
        default=TracePersistence.COMPACT.value,
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help=(
            "Output directory name to leave at `full` (repeatable). Use it for "
            "models whose recovery, LOSO or plot regeneration is still to run."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Report and change nothing.")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    env.set_output_root(args.output_dir)
    root = env.output_root()

    tier = TracePersistence(args.tier)
    excluded = set(args.exclude)
    directories = [
        d for d in _model_dirs(root, args.models) if os.path.basename(d) not in excluded
    ]
    if excluded:
        console.print(f"[dim]Leaving at full: {', '.join(sorted(excluded))}[/dim]")

    # Refuse a rewrite if this model has a live or unidentifiable staging entry.
    # Stale entries and live fits of other models do not block compaction.
    staging = os.path.join(root, STAGING_DIRNAME)
    if os.path.isdir(staging):
        entries = os.listdir(staging)
        for directory in directories:
            name = os.path.basename(directory)
            model_id = name.split("-", 1)[0]
            racing = [e for e in entries if e.startswith((f"{model_id}-", f"{name}-")) and _is_live(e)]
            if racing:
                console.print(
                    f"[bold red]{name} is mid-promotion ({racing[0]}); rewriting "
                    "its trace now could race the fit. Exclude it or wait.[/bold red]"
                )
                return 1

    rows = []
    failed = False
    for directory in directories:
        if not os.path.isfile(os.path.join(directory, TRACE_FILENAME)):
            failed = True
            console.print(f"[yellow]{os.path.basename(directory)}: no trace.nc[/yellow]")
            continue
        try:
            rows.append(compact_one(directory, tier, dry_run=args.dry_run))
        except Exception as exc:
            failed = True
            console.print(f"[bold red]{os.path.basename(directory)}: {exc}[/bold red]")
            rows.append({"model": os.path.basename(directory), "status": f"FAILED: {exc}"})

    if rows:
        import pandas as pd

        dataframe_table(
            pd.DataFrame(rows),
            title=f"Trace persistence -> {tier.value}"
            + (" [dry run]" if args.dry_run else ""),
        )
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
