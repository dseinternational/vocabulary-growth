# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Exercise how the PowerShell driver starts other processes, without fitting."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

DRIVER = Path(__file__).parents[1] / "scripts" / "run_replication.ps1"
PWSH = shutil.which("pwsh")
pytestmark = pytest.mark.skipif(PWSH is None, reason="requires PowerShell 7")

# Loads the driver's functions without running it. Then gives every declared
# parameter a value and starts a child, declared with the driver's own parameter
# block, that records what it was bound to.
HARNESS = r"""
param([string] $Driver, [string] $Directory)
$ast = [System.Management.Automation.Language.Parser]::ParseFile($Driver, [ref]$null, [ref]$null)
$isFunction = { $args[0] -is [System.Management.Automation.Language.FunctionDefinitionAst] }
foreach ($function in $ast.FindAll($isFunction, $false)) {
    . ([scriptblock]::Create($function.Extent.Text))
}
$bound = [ordered]@{}
foreach ($parameter in $ast.ParamBlock.Parameters) {
    $name = $parameter.Name.VariablePath.UserPath
    $bound[$name] = switch ($parameter.StaticType) {
        ([switch])   { [switch]$true }
        ([int])      { 3 }
        ([double])   { 16.5 }
        ([string[]]) { , @('vg01', 'vg02') }
        default {
            switch ($name) {
                'Scope'            { 'all' }
                'TracePersistence' { 'compact' }
                default            { "a `"$name`" value\" }
            }
        }
    }
}
$child = Join-Path $Directory 'child script.ps1'
$record = Join-Path $Directory 'bound.json'
Set-Content $child ("[CmdletBinding()]`n" + $ast.ParamBlock.Extent.Text +
    "`n`$PSBoundParameters | ConvertTo-Json | Set-Content '$record'")
$arguments = @('-NoProfile', '-File', $child) + (Get-DetachedArguments $bound 'the checkout')
Start-Process (Get-Process -Id $PID).Path (Join-ProcessArguments $arguments) -NoNewWindow -Wait
ConvertTo-Json @($bound.Keys)
"""


def test_a_detached_child_is_bound_to_every_argument_of_its_parent(tmp_path):
    harness = tmp_path / "harness.ps1"
    harness.write_text(HARNESS, encoding="utf-8")
    result = subprocess.run(
        [PWSH, "-NoProfile", "-File", harness, "-Driver", DRIVER, "-Directory", tmp_path],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    declared = set(json.loads(result.stdout))
    bound = json.loads((tmp_path / "bound.json").read_text(encoding="utf-8-sig"))

    assert set(bound) == declared - {"Detach"}
    assert bound["RepoRoot"] == "the checkout"
    assert bound["OutputDir"] == 'a "OutputDir" value\\'
    assert bound["Models"] == ["vg01,vg02"]
    assert bound["MinFreeGB"] == 16.5


@pytest.mark.skipif(sys.platform == "win32", reason="-Detach is supported on Windows")
def test_detach_is_refused_where_it_cannot_start_a_child(tmp_path):
    output = tmp_path / "output"
    result = subprocess.run(
        [PWSH, "-NoProfile", "-File", DRIVER, "-Detach", "-OutputDir", output],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1
    assert "only on Windows" in result.stderr
    assert "started" not in result.stdout
    assert not output.exists()


@pytest.mark.slow  # The driver polls its running fits every 15 seconds.
@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in uv is a POSIX script")
def test_a_fit_receives_an_output_path_that_contains_a_space(tmp_path):
    checkout = tmp_path / "checkout"
    (checkout / ".venv/bin").mkdir(parents=True)
    (checkout / ".venv/bin/python").touch()
    (checkout / "pyproject.toml").touch()
    git = ["git", "-C", checkout, "-c", "user.name=test", "-c", "user.email=test"]
    subprocess.run([*git, "init", "--quiet"], check=True)
    subprocess.run([*git, "add", "--all"], check=True)
    subprocess.run(
        [*git, "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "test"], check=True
    )

    calls = tmp_path / "calls"
    tools = tmp_path / "tools"
    tools.mkdir()
    uv = tools / "uv"
    # The compatibility check fails, so the driver goes on to launch the fit.
    uv.write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$@" >> "{calls}"\n[ "$3" != scripts/check_fit.py ]\n'
    )
    uv.chmod(0o755)
    output = tmp_path / "output root"
    result = subprocess.run(
        [
            PWSH, "-NoProfile", "-File", DRIVER, "-RepoRoot", checkout, "-OutputDir", output,
            "-Models", "vg01", "-NoSync", "-NoDescriptives", "-NoCompare", "-NoRender", "-NoUpload",
        ],
        capture_output=True, text=True, check=False,
        env={**os.environ, "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    fit = calls.read_text().split("scripts/fit_model.py\n")[1].splitlines()
    assert fit == ["vg01", "--config", "rep", "--output-dir", str(output)]
