# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Run these classification checks without installing the project environment."""

import copy
import importlib.util
import json
import re
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "ci_changes", ROOT / "scripts/ci_changes.py"
)
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


class ChangeClassificationTests(unittest.TestCase):
    def setUp(self):
        self.lock = {
            "version": 1,
            "package": [
                {
                    "name": "dse-vocab-growth",
                    "dependencies": [{"name": "numpy"}],
                    "dev-dependencies": {"dev": [{"name": "ruff"}, {"name": "pytest"}]},
                },
                {"name": "ruff", "version": "1"},
                {"name": "numpy", "version": "1"},
                {"name": "pytest", "version": "1"},
            ],
        }

    def test_only_exclusive_tool_dependencies_are_removed(self):
        changed = copy.deepcopy(self.lock)
        changed["package"][1]["version"] = "2"
        self.assertEqual(
            ci.lock_without_tools(self.lock), ci.lock_without_tools(changed)
        )
        for name in ("numpy", "pytest"):
            changed = copy.deepcopy(self.lock)
            next(p for p in changed["package"] if p["name"] == name)["version"] = "2"
            self.assertNotEqual(
                ci.lock_without_tools(self.lock), ci.lock_without_tools(changed)
            )

    def test_a_tool_dependency_shared_with_the_runtime_is_kept(self):
        self.lock["package"][1]["dependencies"] = [{"name": "numpy"}]
        self.assertIn(
            "numpy", {p["name"] for p in ci.lock_without_tools(self.lock)["package"]}
        )

    def test_unknown_paths_and_tested_documentation_run_everything(self):
        for path in (
            "AGENTS.md",
            "docs/models/README.md",
            "docs/models/vg01/index.qmd",
            "docs/comparison/index.qmd",
            "docs/report/methods-models.qmd",
            "docs/runbooks/full-refit.md",
            "docs/template.docx",
            "docs/filter.py",
            "notes/script.py",
            "pnpm-lock.yaml",
            "pnpm-workspace.yaml",
            "new-file.xyz",
            "src/new.py",
        ):
            with self.subTest(path=path):
                self.assertTrue(
                    ci.needs_full_checks([path], lambda _: "", lambda _: "")
                )

    def test_documentation_that_no_test_reads_skips_the_models(self):
        for path in (
            "README.md",
            "data/readme.md",
            "docs/report/_quarto.yml",
            "docs/report/diagrams/figure.dot",
            "docs/report/references.bib",
            "docs/runbooks/vm-refit.md",
            "notes/note.md",
        ):
            with self.subTest(path=path):
                self.assertFalse(
                    ci.needs_full_checks([path], lambda _: "", lambda _: "")
                )

    def test_moving_code_into_the_documentation_runs_everything(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*arguments):
                subprocess.run(
                    [
                        "git",
                        *("-c", "user.name=test"),
                        *("-c", "user.email=test@example.org"),
                        *("-c", "commit.gpgsign=false"),
                        *("-c", "diff.renames=true"),
                        *arguments,
                    ],
                    cwd=root,
                    check=True,
                    capture_output=True,
                )

            (root / "data").mkdir()
            (root / "notes").mkdir()
            (root / "data/words.csv").write_text("word,count\nball,3\n")
            git("init")
            git("add", ".")
            git("commit", "-m", "base")
            git("tag", "base")
            git("mv", "data/words.csv", "notes/words.csv")
            git("commit", "-m", "move")
            output = root / "output.txt"
            arguments = ["--base", "base", "--github-output", str(output)]
            with (
                mock.patch.object(ci, "ROOT", root),
                mock.patch("sys.argv", ["ci_changes.py", "classify", *arguments]),
            ):
                ci.main()
            self.assertEqual(output.read_text(), "code=true\n")

    def test_missing_or_malformed_locks_run_everything(self):
        for source in ("not TOML", "version = 1"):
            self.assertTrue(
                ci.needs_full_checks(
                    ["uv.lock"],
                    lambda _, source=source: source,
                    lambda _, source=source: source,
                )
            )

    def test_real_tool_updates_do_not_change_the_runtime_lock(self):
        # Also fails when TOOLS names a tool the lock no longer contains.
        lock = tomllib.loads((ROOT / "uv.lock").read_text())
        for tool in sorted(ci.TOOLS):
            with self.subTest(tool=tool):
                updated = copy.deepcopy(lock)
                next(p for p in updated["package"] if p["name"] == tool)[
                    "version"
                ] = "next"
                self.assertEqual(
                    ci.lock_without_tools(lock), ci.lock_without_tools(updated)
                )

    def test_real_type_checker_bump_skips_models(self):
        old = (ROOT / "pyproject.toml").read_text()
        new = re.sub(r'"ty>=[^"]+"', '"ty>=99"', old, count=1)
        self.assertNotEqual(old, new)
        self.assertFalse(
            ci.needs_full_checks(["pyproject.toml"], lambda _: old, lambda _: new)
        )

    def test_node_tool_update_skips_models_but_script_changes_do_not(self):
        old = {"devDependencies": {"cspell": "1"}, "scripts": {"spellcheck": "cspell"}}
        new = copy.deepcopy(old)
        new["devDependencies"]["cspell"] = "2"
        self.assertFalse(
            ci.needs_full_checks(
                ["package.json"], lambda _: json.dumps(old), lambda _: json.dumps(new)
            )
        )
        new["scripts"]["spellcheck"] = "different"
        self.assertTrue(
            ci.needs_full_checks(
                ["package.json"], lambda _: json.dumps(old), lambda _: json.dumps(new)
            )
        )


if __name__ == "__main__":
    unittest.main()
