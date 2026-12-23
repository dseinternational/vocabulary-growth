# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The dispersion calibration's commands and its standard errors.

The estimator's own recovery is checked by the slow tests in
``test_kappa_conditional_calibration.py``.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

_SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "kappa_conditional_calibration.py"
_SPEC = importlib.util.spec_from_file_location("kappa_commands_script", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
kc = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = kc
_SPEC.loader.exec_module(kc)


def _design(**basis):
    rng = np.random.default_rng(3)
    age = np.repeat(np.arange(10.0, 26.0), 10)
    rows = np.arange(age.size)
    return kc.Design(
        age=age, y=rng.integers(40, 400, age.size), n_trials=np.full(age.size, 810.0),
        subject=rows // 2, study=rows % 3, **{"min_cell": 1, **basis},
    )


@dataclass(frozen=True)
class _SyntheticPool(kc.Pool):
    def design(self, **basis):
        return _design(**basis)


@pytest.fixture
def fits(monkeypatch):
    """Record each requested fit in place of running it."""
    recorded = []

    class _Fitted:
        nll, tau, lam_old = 0.0, 1.0, 1.0

        def summary(self, label=""):
            return label

    def fit(design, anchors, **_options):
        recorded.append((design.mean, design.B.shape[1], anchors))
        return _Fitted()

    monkeypatch.setattr(kc, "fit", fit)
    monkeypatch.setitem(kc.POOLS, "synthetic", _SyntheticPool("Synthetic", "", None, (12.0, 20.0)))
    return recorded


def test_recovery_refits_with_the_requested_mean_model(fits):
    kc.main(["--recover", "--mean", "spline", "--knots", "6", "synthetic"])
    n_columns = _design(mean="spline", n_knots=6).B.shape[1]
    assert {(mean, columns) for mean, columns, _ in fits} == {("spline", n_columns)}

    fits.clear()
    kc.main(["--recover", "synthetic"])
    assert {mean for mean, _, _ in fits} == {"saturated"}


@pytest.mark.parametrize("mode", ["--recover", "--loading"])
def test_anchor_overrides_reach_every_mode(fits, mode, capsys):
    kc.main([mode, "--anchors", "14,24", "synthetic"])
    assert {anchors for _, _, anchors in fits} == {(14.0, 24.0)}
    assert "24" in capsys.readouterr().out


def test_a_pinned_tau_still_gives_dispersion_standard_errors():
    """The models without child effects are calibrated with `tau` pinned."""
    result = kc.fit(_design(), (12.0, 20.0), n_nodes=8, tau_fixed=1e-6, standard_errors=True)
    assert np.isnan(result.se[0])
    assert np.all(result.se[1:] > 0)
    assert "SE: tau fixed  kappa_min" in result.summary()
    assert "corr(log tau" not in result.summary()


def test_an_indefinite_curvature_gives_no_standard_errors():
    """A negative variance must not be reported as if it were positive."""
    layout = kc._layout(_design())
    curvature = np.eye(layout["n_params"])
    curvature[layout["log_kmin"], layout["log_kmin"]] = -4.0
    se, corr = kc._curvature(curvature, layout, tau_fixed=False)
    assert np.isnan(se).all() and np.isnan(corr).all()

    result = kc.Result(
        design=None, anchor_ages=(12.0, 20.0), nll=0.0, tau=1.0, kappa_min=1.0,
        excess_young=1.0, excess_old=1.0, theta=np.zeros(1), converged=True, se=se, corr=corr,
    )
    assert "SE: unavailable" in result.summary()
