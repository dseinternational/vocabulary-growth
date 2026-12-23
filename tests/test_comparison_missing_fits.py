# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Cross-validation comparisons on an output root that holds only some of their fits.

Both scripts skip a model without a trace. The run must then finish and record
the fits it did read: a failure at the end leaves tables that no manifest entry
claims.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import xarray as xr

from vocab_growth.comparisons_provenance import COMPARISON_MANIFEST_FILENAME


def _script(name: str, monkeypatch, tmp_path: Path):
    """The script as a module, reading and writing under ``tmp_path``."""
    path = Path(__file__).parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_missing_fits", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered for the dataclass decorator, which looks its module up by name.
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(module, "OUT_DIR", str(tmp_path / "comparisons"))
    monkeypatch.setattr(module.az, "from_netcdf", lambda path: xr.DataTree.from_dict(
        {"posterior": xr.Dataset({"alpha": (("chain", "draw"), [[0.0, 1.0]])})}
    ))
    return module


def _fit(tmp_path: Path, folder: str) -> None:
    directory = tmp_path / "models" / folder
    directory.mkdir(parents=True)
    (directory / "trace.nc").touch()
    (directory / "fit_manifest.json").write_text("{}")


def _recorded(tmp_path: Path, script: str) -> dict:
    manifest = tmp_path / "comparisons" / COMPARISON_MANIFEST_FILENAME
    return json.loads(manifest.read_text())["scripts"][script]


@pytest.fixture
def loso(monkeypatch, tmp_path):
    module = _script("loso_compare", monkeypatch, tmp_path)
    monkeypatch.setattr(module, "load_analysis_frame", lambda: pd.DataFrame({"subject_code": [0, 1]}))
    monkeypatch.setattr(module, "require_full_trace", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "read_sampled_parameters_attr", lambda idata: ["alpha"])
    monkeypatch.setattr(module, "missing_deterministics", lambda *args: [])
    monkeypatch.setattr(module, "aggregate_to_subject", lambda idata, frame: idata)
    monkeypatch.setattr(module, "to_marginal_idata", lambda idata, *args, **kwargs: idata)
    monkeypatch.setattr(module, "sampled_parameter_reff", lambda *args, **kwargs: 1.0)
    monkeypatch.setattr(module.az, "loo", lambda *args, **kwargs: "loo")
    monkeypatch.setattr(module, "_summary_row", lambda label, loo, reff: {"label": label, "elpd_loo": -1.0})
    return module


def test_leave_one_child_out_records_only_the_fits_it_read(loso, tmp_path):
    folder = loso.SPECS[0].folder
    _fit(tmp_path, folder)
    loso.main()
    entry = _recorded(tmp_path, "loso_compare.py")
    assert set(entry["contributing_fits"]) == {folder}
    assert entry["outputs"] == ["loso_compare_summary.csv", "loso_loo_VG07.csv"]


def test_leave_one_child_out_stops_when_no_fit_is_present(loso, tmp_path):
    with pytest.raises(SystemExit, match="No model had a trace"):
        loso.main()
    assert not list((tmp_path / "comparisons").iterdir())


def test_loo_skips_the_pair_when_one_of_its_fits_is_missing(monkeypatch, tmp_path, capsys):
    loo = _script("loo_compare", monkeypatch, tmp_path)
    folder = loo.MODEL_LABELS["VG05"]
    _fit(tmp_path, folder)

    def per_model_loo(**_options):
        (tmp_path / "comparisons" / "loo_VG05.csv").write_text("label\ny_joint\n")

    monkeypatch.setattr(loo, "per_model_loo", per_model_loo)
    monkeypatch.setattr(loo, "require_current_fit", lambda *args, **kwargs: [])
    monkeypatch.setattr(loo, "_attach_joint_log_likelihood", lambda idata: None)
    monkeypatch.setattr(sys, "argv", ["loo_compare.py"])
    # Only the fits on disk can be read.
    monkeypatch.setattr(loo.az, "from_netcdf", lambda path: Path(path).read_bytes())
    loo.main()
    assert "VG07: trace not found" in capsys.readouterr().out
    entry = _recorded(tmp_path, "loo_compare.py")
    assert set(entry["contributing_fits"]) == {folder}
    assert entry["outputs"] == ["loo_VG05.csv"]
