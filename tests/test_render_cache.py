# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""A model page's render checkpoint follows the comparison files the page reads."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from vocab_growth import environment as env
from vocab_growth import render_cache

MODEL_PAGES = Path(__file__).resolve().parents[1] / "docs" / "models"


def _touch(path: Path, text: str = "a\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def output_root(tmp_path: Path) -> Path:
    """An output root with one model directory and comparisons for several models."""
    (tmp_path / "models" / "VG26-test").mkdir(parents=True)
    comparisons = tmp_path / "comparisons"
    for name in (
        "recovery/recovery_matrix_vg26.csv",
        "recovery/recovery_vg26_r01.csv",
        "recovery/recovery_vg26_r01_aggregates.csv",
        "recovery/recovery_matrix_vg21.csv",
        "sensitivity/robustness_matrix_vg26.csv",
        "sensitivity/vg26-single-admin.csv",
        "sensitivity/robustness_matrix_vg21.csv",
        # Pages read neither other subdirectories nor the comparisons root.
        "kfold/kfold_vg21_vg26.csv",
        "loo_vg26.csv",
    ):
        _touch(comparisons / name)
    return tmp_path


def test_page_inputs_are_the_models_recovery_and_robustness_files(output_root):
    found = render_cache.page_comparison_inputs(str(output_root / "models" / "VG26-test"), "VG26")

    assert sorted(p.name for p in found) == [
        "recovery_matrix_vg26.csv",
        "recovery_vg26_r01.csv",
        "recovery_vg26_r01_aggregates.csv",
        "robustness_matrix_vg26.csv",
        "vg26-single-admin.csv",
    ]


def test_the_model_key_matches_only_as_a_whole_token(tmp_path):
    model_dir = tmp_path / "models" / "VG02-test"
    model_dir.mkdir(parents=True)
    _touch(tmp_path / "comparisons" / "recovery" / "recovery_matrix_vg02.csv")
    _touch(tmp_path / "comparisons" / "recovery" / "recovery_matrix_vg020.csv")
    _touch(tmp_path / "comparisons" / "recovery" / "recovery_matrix_avg02.csv")

    found = render_cache.page_comparison_inputs(str(model_dir), "VG02")

    assert [p.name for p in found] == ["recovery_matrix_vg02.csv"]


def test_no_model_id_means_no_comparison_inputs(output_root):
    assert render_cache.page_comparison_inputs(str(output_root / "models" / "VG26-test"), None) == []


def test_a_new_or_changed_comparison_invalidates_only_its_models_render(output_root, monkeypatch, tmp_path_factory):
    docs = tmp_path_factory.mktemp("docs")
    monkeypatch.setattr(env, "DOCS_DIR", str(docs))
    monkeypatch.setattr(render_cache, "runtime_identity", lambda: {})
    monkeypatch.setattr(render_cache.subprocess, "check_output", lambda *a, **k: "quarto")
    model_dir = str(output_root / "models" / "VG26-test")

    def files():
        return render_cache.render_inputs(model_dir, "VG26")["files"]

    before = files()
    _touch(output_root / "comparisons" / "sensitivity" / "robustness_matrix_vg21.csv", "changed\n")
    assert files() == before, "another model's comparison must not force this page to re-render"

    _touch(output_root / "comparisons" / "recovery" / "recovery_vg26_r02.csv")
    added = files()
    assert added != before, "a newly written recovery file must invalidate the render"

    _touch(output_root / "comparisons" / "sensitivity" / "robustness_matrix_vg26.csv", "changed\n")
    rewritten = files()
    assert rewritten != added, "a rewritten robustness matrix must invalidate the render"

    (output_root / "comparisons" / "recovery" / "recovery_vg26_r02.csv").unlink()
    assert files() != rewritten, "a removed recovery file must invalidate the render"


def test_the_checkpoint_follows_every_comparison_a_model_page_reads(tmp_path):
    """The checkpoint's search repeats each page's `comparison_path`; keep them in step.

    A page that read a file the checkpoint does not hash, from another base or
    subdirectory or under a name without the model key, would be served stale.
    """
    checked = 0
    for page in sorted(MODEL_PAGES.glob("vg*/index.qmd")):
        text = page.read_text(encoding="utf-8")
        reads = re.findall(r'comparison_path\("([^"]+)"\)', text)
        if not reads:
            continue
        definition = text[text.index("def comparison_path("):].split("return None", 1)[0]
        bases = tuple(re.findall(r'Path\("([^"]+)"\)', definition))
        assert bases == render_cache.PAGE_COMPARISON_BASES, page

        key = page.parent.name
        root = tmp_path / key
        model_dir = root / "models" / f"{key.upper()}-test"
        model_dir.mkdir(parents=True)
        for name in reads:
            _touch(root / "comparisons" / name)
        found = render_cache.page_comparison_inputs(str(model_dir), key.upper())
        assert sorted(p.name for p in found) == sorted(Path(name).name for name in reads), page
        checked += 1
    assert checked, "no model page calls comparison_path; this test's pattern has drifted"
