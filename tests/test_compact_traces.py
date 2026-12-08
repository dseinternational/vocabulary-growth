# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check whether a trace-promotion staging entry may still be active.

A parsed PID uses the portable ``psutil.pid_exists`` probe. A name that
cannot be parsed, or a probe that raises, is treated as live so compaction
cannot rewrite a potentially active fit. ``/proc`` is unavailable on native
Windows, and ``os.kill(pid, 0)`` is not a portable existence check.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import xarray as xr

from vocab_growth.fit_artifacts import (
    FitValidationError,
    TracePersistence,
    create_staging_root,
)

_SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "compact_traces.py"
_SPEC = importlib.util.spec_from_file_location("compact_traces_script", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

_is_live = _MODULE._is_live

# A well-formed staging name: `<config_name>-<timestamp>-<pid>-<hash>`.
_STAGING_ENTRY = "VG03-age-spoken-td-20260814T120000-4242-deadbeef"


def test_parseable_name_with_existing_pid_is_live(monkeypatch):
    seen = []

    def pid_exists(pid):
        seen.append(pid)
        return True

    monkeypatch.setattr(_MODULE.psutil, "pid_exists", pid_exists)
    assert _is_live(_STAGING_ENTRY) is True
    # The PID probed is the one embedded in the name, parsed as an integer.
    assert seen == [4242]


def test_parseable_name_with_dead_pid_is_not_live(monkeypatch):
    monkeypatch.setattr(_MODULE.psutil, "pid_exists", lambda pid: False)
    assert _is_live(_STAGING_ENTRY) is False


def test_unparseable_name_is_live(monkeypatch):
    # The probe must not even be consulted for a name that cannot be parsed:
    # the conservative direction is to refuse.
    def pid_exists(pid):  # pragma: no cover - reaching this is the failure
        raise AssertionError("pid_exists consulted for an unparseable name")

    monkeypatch.setattr(_MODULE.psutil, "pid_exists", pid_exists)
    assert _is_live("not-a-staging-name") is True
    assert _is_live("VG03-age-spoken-td-20260814T120000-notapid-deadbeef") is True


def test_probe_raising_is_live(monkeypatch):
    def pid_exists(pid):
        raise OSError("probe failed")

    monkeypatch.setattr(_MODULE.psutil, "pid_exists", pid_exists)
    assert _is_live(_STAGING_ENTRY) is True


def test_own_pid_reads_as_live_without_monkeypatching():
    # An end-to-end probe against the real psutil: this process certainly
    # exists, so a staging entry carrying its PID must read as live.
    import os

    assert _is_live(f"VG03-age-spoken-td-20260814T120000-{os.getpid()}-deadbeef") is True


@pytest.fixture
def fit(tmp_path):
    path = tmp_path / "models" / "VG03-age-spoken-td"
    path.mkdir(parents=True)
    trace = xr.DataTree.from_dict({"/posterior": xr.Dataset(
        {"eta": ("draw", [1.0]), "f_obs": ("obs_id", [0.0])}
    )})
    trace.to_netcdf(path / "trace.nc")
    (path / "fit_manifest.json").write_text(json.dumps({
        "artefacts": {"trace": {"persistence": "full", "sampled_parameters": ["eta"]}}
    }))
    (path / "index.html").write_text("model report")
    return path


def test_compaction_keeps_parameter_metadata_and_the_report(fit):
    row = _MODULE.compact_one(str(fit), TracePersistence.COMPACT, dry_run=False)
    assert row["status"] == "rewritten"
    record = json.loads((fit / "fit_manifest.json").read_text())["artefacts"]["trace"]
    assert record["sampled_parameters"] == ["eta"]
    assert record["dropped"] == {"posterior": ["f_obs"]}
    assert record["persistence"] == "compact"
    with xr.open_datatree(fit / "trace.nc") as tree:
        assert set(tree["posterior"].data_vars) == {"eta"}
    assert (fit / "index.html").read_text() == "model report"


def test_compaction_honours_the_manifest_sampled_parameters(fit):
    manifest = fit / "fit_manifest.json"
    record = json.loads(manifest.read_bytes())
    record["artefacts"]["trace"]["sampled_parameters"].append("f_obs")
    manifest.write_text(json.dumps(record))
    assert _MODULE.compact_one(str(fit), TracePersistence.COMPACT, dry_run=False)["dropped"] == 0
    with xr.open_datatree(fit / "trace.nc") as tree:
        assert "f_obs" in tree["posterior"].data_vars


def test_compaction_refuses_an_empty_manifest(fit):
    manifest = fit / "fit_manifest.json"
    manifest.write_text("{}")
    with pytest.raises(FitValidationError, match="empty"):
        _MODULE.compact_one(str(fit), TracePersistence.COMPACT, dry_run=False)
    assert manifest.read_text() == "{}"


def test_dry_run_does_not_write_to_the_fit_volume(fit):
    root = fit.parent.parent
    before = set(root.rglob("*"))
    row = _MODULE.compact_one(str(fit), TracePersistence.MINIMAL, dry_run=True)
    assert row["status"] == "would rewrite"
    assert set(root.rglob("*")) == before


def test_failed_manifest_write_preserves_full_fit_and_exits_nonzero(fit, monkeypatch):
    def fail(*args):
        raise OSError("unwritable manifest")

    monkeypatch.setattr(_MODULE, "write_json_atomic", fail)
    monkeypatch.setattr(sys, "argv", ["compact_traces.py", "--output-dir", str(fit.parent.parent)])
    try:
        assert _MODULE.main() == 1
    finally:
        _MODULE.env.set_output_root(None)
    with xr.open_datatree(fit / "trace.nc") as tree:
        assert "f_obs" in tree["posterior"].data_vars
    record = json.loads((fit / "fit_manifest.json").read_text())["artefacts"]["trace"]
    assert record["persistence"] == "full"


def test_compaction_recognises_a_live_short_model_id(fit, monkeypatch):
    create_staging_root(str(fit.parent.parent), "VG03")
    monkeypatch.setattr(sys, "argv", ["compact_traces.py", "--output-dir", str(fit.parent.parent)])
    try:
        assert _MODULE.main() == 1
    finally:
        _MODULE.env.set_output_root(None)
    with xr.open_datatree(fit / "trace.nc") as tree:
        assert "f_obs" in tree["posterior"].data_vars
