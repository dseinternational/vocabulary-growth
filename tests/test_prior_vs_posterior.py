# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check which priors the prior-to-posterior overlay draws, and its options."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

_SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "prior_vs_posterior.py"
_SPEC = importlib.util.spec_from_file_location("prior_vs_posterior_script", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
pvp = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = pvp
_SPEC.loader.exec_module(pvp)


@pytest.mark.parametrize("model, signing", [
    ("VG14", {"eta_sign", "p_slope_mid_sign"}),
    ("VG15", {"eta_sign", "p_slope_mid_sign", "log_psi", "log_conc", "tau_sign"}),
    ("VG20", set()),
])
def test_the_overlay_draws_every_prior_the_table_reports(model, signing, tmp_path, monkeypatch):
    label, definition = pvp.MODEL_LABELS[model]
    priors = pvp.model_priors(definition)
    draws = np.random.default_rng(0).uniform(0.2, 0.8, size=(2, 20))
    trace = xr.DataTree.from_dict(
        {"posterior": xr.Dataset({name: (("chain", "draw"), draws) for name in priors})}
    )
    (tmp_path / label).mkdir()
    (tmp_path / label / "trace.nc").touch()
    drawn = []
    monkeypatch.setattr(pvp, "MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(pvp, "require_current_fit", lambda *args, **kwargs: [])
    monkeypatch.setattr(pvp.az, "from_netcdf", lambda path: trace)
    monkeypatch.setattr(pvp, "_plot_panel", lambda ax, name, prior, samples: drawn.append(name))
    pvp.overlay_model(model, label, definition)
    assert drawn == list(priors)
    assert signing <= set(drawn)


def test_the_table_does_not_accept_stale_fits(monkeypatch, capsys):
    """It always skips one, so the flag would promise something it does not do."""
    monkeypatch.setattr(pvp, "write_conflict_table", lambda models: pytest.fail("ran"))
    monkeypatch.setattr(sys, "argv", ["prior_vs_posterior.py", "--table", "--allow-stale-fit"])
    with pytest.raises(SystemExit):
        pvp.main()
    assert "always skips a stale fit" in capsys.readouterr().err
