# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stage, render and publish the comparison book as one unit.

Validate comparison inputs before copying them beside the book source. Collect
the local assets referenced by the rendered page, then verify each published
asset over HTTP. The publication receipt ties a reusable render to its source,
inputs and assets.

Usage::

    uv run python scripts/publish_comparison.py            # stage, render, publish, verify
    uv run python scripts/publish_comparison.py --no-render  # publish what is rendered
    uv run python scripts/publish_comparison.py --dry-run    # stage and render only
    uv run python scripts/publish_comparison.py --run-id <id>  # republish in place

Pass ``--run-id`` with an existing upload's identifier to replace that
publication rather than create a new URL -- which is how a broken publication is
repaired without invalidating a link already circulated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from contextlib import nullcontext
from pathlib import Path

from dse_research_utils.storage.directories import promote_directory
from filelock import FileLock

from vocab_growth import environment as env
from vocab_growth.comparisons_provenance import (
    COMPARISON_MANIFEST_FILENAME,
    _file_sha256,
    validate_comparison_manifest,
)
from vocab_growth.fit_artifacts import (
    promotion_path,
    read_convergence_caveats,
    read_json,
    source_data_hash,
    write_json_atomic,
)
from vocab_growth.publication_checks import (
    describe_failures,
    inspect_report,
    local_failures,
    present_assets,
    verify_published,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOOK_DIR = os.path.join(REPO_ROOT, "docs", "comparison")
BOOK_SOURCE = os.path.join(BOOK_DIR, "index.qmd")
BOOK_HTML = os.path.join(BOOK_DIR, "index.html")
LABEL = "comparison-book"
PROJECT = "vocabulary-growth"
BUNDLE_MARKER = ".comparison-bundle.sha256"
# All comparison books assembled before the ownership marker used this title.
LEGACY_TITLE = "<title>Down syndrome vs typically developing: vocabulary growth comparison</title>"

#: Files in the staged directory that are inputs, not outputs, and must survive
#: the clear. Everything else there is copied in from the comparisons directory.
KEEP = ("index.qmd",)


def validate_inputs(comparisons_dir: str, *, config: str = "rep", allow_caveats: bool = False) -> dict[str, str]:
    """Require current inputs and publication-quality contributing fits first."""
    manifest_path = Path(comparisons_dir) / COMPARISON_MANIFEST_FILENAME
    manifest_bytes = manifest_path.read_bytes() if manifest_path.is_file() else None
    errors, warnings = validate_comparison_manifest(
        comparisons_dir, env.models_output_dir(), source_root=REPO_ROOT,
        current_source_data_hash=source_data_hash(env.DATA_DIR),
        require_publication=True,
        publication_config=config, allow_caveats=allow_caveats,
    )
    if errors or warnings:
        raise SystemExit("Comparison publication refused:\n  " + "\n  ".join(errors + warnings))
    if manifest_bytes is None or manifest_path.read_bytes() != manifest_bytes:
        raise SystemExit("Comparison manifest changed during validation. Retry publication.")
    manifest = json.loads(manifest_bytes)
    if allow_caveats:
        fits = {label for entry in manifest["scripts"].values()
                for label in (entry.get("contributing_fits") or {})}
        for label in sorted(fits):
            for caveat in read_convergence_caveats(os.path.join(env.models_output_dir(), label)):
                print(f"Accepted caveat for {label}: {caveat}")
                print("Disclose this caveat in the comparison report before publication.")
    inputs = {name: entry["output_hashes"][name] for entry in manifest["scripts"].values()
              for name in entry["outputs"]}
    reserved = set(inputs) & {*KEEP, "index.html", "_publication.lock", "_publication_receipt.json", BUNDLE_MARKER}
    if reserved:
        raise SystemExit("Comparison outputs conflict with book files: " + ", ".join(sorted(reserved)))
    inputs[COMPARISON_MANIFEST_FILENAME] = f"sha256:{hashlib.sha256(manifest_bytes).hexdigest()}"
    return inputs


def check_staged_inputs(inputs: dict[str, str]) -> None:
    extras = [name for name in os.listdir(BOOK_DIR)
              if os.path.isfile(os.path.join(BOOK_DIR, name))
              and name not in inputs and name not in (*KEEP, "index.html")
              and not name.startswith("_")]
    if extras:
        raise SystemExit("Unvalidated staged files remain; stage again: " + ", ".join(sorted(extras)))
    for name, digest in inputs.items():
        path = os.path.join(BOOK_DIR, name)
        if not os.path.isfile(path) or _file_sha256(path) != digest:
            raise SystemExit(f"Staged input {name} differs from validated output; stage and render again.")


def render_receipt(inputs: dict[str, str]) -> dict:
    """Tie a reusable render to its inputs, report source and rendered assets."""
    inspection = inspect_report(BOOK_HTML)
    failures = local_failures(inspection)
    if failures:
        raise SystemExit("Rendered comparison is incomplete: " + "; ".join(describe_failures(failures)))
    return {
        "inputs": inputs, "source": _file_sha256(BOOK_SOURCE),
        "rendered": {
            name: _file_sha256(os.path.join(BOOK_DIR, name))
            for name in ["index.html", *present_assets(inspection)]
        },
    }


def stage_inputs(comparisons_dir: str, inputs: dict[str, str]) -> int:
    """Clear the staged copy, then copy the comparison artefacts in fresh.

    Clearing first is the point: without it a file removed from the source
    directory persists here and the book renders against an artefact that no
    longer exists upstream.
    """
    removed = 0
    for name in os.listdir(BOOK_DIR):
        path = os.path.join(BOOK_DIR, name)
        if name in KEEP or name.startswith("_") or not os.path.isfile(path):
            continue
        os.remove(path)
        removed += 1
    copied = 0
    for name in sorted(inputs):
        shutil.copy2(os.path.join(comparisons_dir, name), os.path.join(BOOK_DIR, name))
        copied += 1
    print(
        f"[stage] cleared {removed} stale files, copied {copied} from {comparisons_dir}"
    )
    return copied


def render() -> None:
    """Render the book with Quarto's Python pinned to this environment.

    A bare ``quarto render`` resolved an interpreter without ``yaml`` on
    2026-09-03 and the book died in its first cell.
    """
    environ = dict(os.environ, QUARTO_PYTHON=sys.executable)
    print(f"[render] quarto render {BOOK_SOURCE} (QUARTO_PYTHON={sys.executable})")
    subprocess.run(
        ["quarto", "render", BOOK_SOURCE], check=True, env=environ, cwd=REPO_ROOT
    )


def _check_bundle_owner(bundle: Path) -> None:
    """Replace only an empty directory or a recognised comparison bundle."""
    if not bundle.exists() or (bundle.is_dir() and not any(bundle.iterdir())):
        return
    page = bundle / "index.html"
    marker = bundle / BUNDLE_MARKER
    recognised = False
    if page.is_file() and not page.is_symlink():
        if marker.exists():
            recognised = marker.is_file() and not marker.is_symlink() and marker.read_bytes() == (
                _file_sha256(str(page)).encode("ascii") + b"\n"
            )
        else:
            recognised = LEGACY_TITLE.encode() in page.read_bytes()
    if not recognised:
        raise SystemExit(f"Work directory {bundle} is not a recognised comparison bundle.")
    expected = {"index.html", BUNDLE_MARKER, *present_assets(inspect_report(str(page)))}
    for path in bundle.rglob("*"):
        if (path.is_file() or path.is_symlink()) and path.relative_to(bundle).as_posix() not in expected:
            raise SystemExit(f"Work directory {bundle} contains files outside its comparison bundle.")


def collect(destination: str, *, lock: FileLock | None = None) -> list[str]:
    """Assemble exactly the page and the assets it references.

    A reference the page makes that no upload could satisfy -- a figure that was
    never written, a link out of the published directory, a construct whose
    target cannot be determined -- stops the collection here. Before the shared
    inspection those were silently dropped, so the page published referring to
    a file nobody had noticed was absent, which is the 2026-09-03 failure in a
    different disguise.
    """
    inspection = inspect_report(BOOK_HTML)
    failures = local_failures(inspection)
    if failures:
        listed = "\n  ".join(describe_failures(failures))
        raise SystemExit(
            f"[collect] {BOOK_HTML} requires {len(failures)} file(s) that cannot "
            f"be published:\n  {listed}\nRe-render the book, or correct the "
            "reference, before publishing."
        )
    assets = present_assets(inspection)
    bundle = promotion_path(destination)
    book = Path(BOOK_DIR).resolve()
    if bundle.is_relative_to(book) or book.is_relative_to(bundle) or bundle.is_symlink():
        raise SystemExit("Choose a work directory separate from the comparison book.")

    bundle.parent.mkdir(parents=True, exist_ok=True)
    if lock is None:
        lock = FileLock(bundle.parent / f".{bundle.name}.lock")
    with lock, tempfile.TemporaryDirectory(dir=bundle.parent) as tmp:
        _check_bundle_owner(bundle)
        staged = Path(tmp) / "bundle"
        staged.mkdir()
        if BUNDLE_MARKER in assets:
            raise SystemExit(f"The comparison book references its private ownership marker {BUNDLE_MARKER}.")
        for name in ["index.html", *assets]:
            target = staged / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(book / name, target)
        (staged / BUNDLE_MARKER).write_bytes(_file_sha256(str(staged / "index.html")).encode("ascii") + b"\n")
        backup = bundle.parent / f".{bundle.name}-previous-{uuid.uuid4().hex}"
        result = promote_directory(staged, bundle, backup=backup, lock=nullcontext())
        if result.backup:
            shutil.rmtree(result.backup)
    print(f"[collect] index.html plus {len(assets)} referenced assets")
    return assets


def verify(base_url: str, assets: list[str], timeout: float = 30.0) -> list[str]:
    """Request every published asset; return the ones that did not return 200.

    ``base_url`` is the published page's own URL; the assets sit beside it.
    Shared with the model-report upload through ``publication_checks`` since
    #289 task 4.10, so the two paths cannot drift.
    """
    return describe_failures(
        verify_published(
            base_url.rsplit("/", 1)[0], ["index.html", *assets], timeout=timeout
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None, help="output root (see fit_model.py)")
    parser.add_argument("--config", default="rep", help="Expected reporting sampling configuration.")
    parser.add_argument("--allow-caveats", action="store_true",
                        help="Permit recorded convergence caveats; hard convergence checks still apply.")
    parser.add_argument(
        "--run-id", default=None, help="republish into an existing upload id"
    )
    parser.add_argument(
        "--no-stage", action="store_true", help="use the staged inputs as they are"
    )
    parser.add_argument(
        "--no-render", action="store_true", help="publish the rendered page as it is"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="stage and render, do not publish"
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="where to assemble the upload (default: alongside the output root)",
    )
    args = parser.parse_args()

    env.set_output_root(args.out)
    comparisons_dir = env.comparisons_output_dir()
    inputs = validate_inputs(comparisons_dir, config=args.config, allow_caveats=args.allow_caveats)
    # Distinct output roots still stage beside the same Quarto source.
    with FileLock(Path(BOOK_DIR) / "_publication.lock"):
        _publish(args, comparisons_dir, inputs)


def _publish(args, comparisons_dir, inputs) -> None:
    receipt_path = os.path.join(BOOK_DIR, "_publication_receipt.json")
    if args.no_render:
        check_staged_inputs(inputs)
        if not os.path.isfile(receipt_path) or read_json(receipt_path) != render_receipt(inputs):
            raise SystemExit("Rendered book has no matching publication receipt; stage and render again.")
    else:
        if not args.no_stage:
            stage_inputs(comparisons_dir, inputs)
        check_staged_inputs(inputs)
        render()
        check_staged_inputs(inputs)
        write_json_atomic(receipt_path, render_receipt(inputs))
    if not os.path.isfile(BOOK_HTML):
        raise SystemExit(f"{BOOK_HTML} does not exist; render the book first")

    work_dir = promotion_path(args.work_dir or os.path.join(env.output_root(), "publish", LABEL))
    work_dir.parent.mkdir(parents=True, exist_ok=True)
    bundle_lock = FileLock(work_dir.parent / f".{work_dir.name}.lock")
    with bundle_lock:
        assets = collect(str(work_dir), lock=bundle_lock)
        if args.dry_run:
            print(f"[dry-run] assembled {work_dir}; not published")
            return
        _upload_and_verify(work_dir, assets, args.run_id)


def _upload_and_verify(work_dir: Path, assets: list[str], run_id: str | None) -> None:
    from dse_research_utils.storage.azure import upload_directory_to_blob_storage

    result = upload_directory_to_blob_storage(
        work_dir, LABEL, project=PROJECT, run_id=run_id, skip=lambda name: name == BUNDLE_MARKER,
    )
    print(f"[published] {result.report_url}")

    failures = verify(result.report_url, assets)
    if failures:
        print(
            f"\n[FAILED] {len(failures)} of {len(assets) + 1} published files did not return 200:"
        )
        for failure in failures[:20]:
            print(f"   {failure}")
        raise SystemExit(1)
    print(f"[verified] index.html and all {len(assets)} referenced assets return 200")


if __name__ == "__main__":
    main()
