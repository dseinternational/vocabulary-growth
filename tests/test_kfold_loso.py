# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Regression tests for nested held-out scoring in ``kfold_loso``."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.stats import betabinom

from vocab_growth.comparisons_provenance import validate_comparison_manifest

_SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "kfold_loso.py"
_SPEC = importlib.util.spec_from_file_location("kfold_loso_script", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

N_TRIALS = _MODULE.N_TRIALS
holdout_subject_elpds = _MODULE.holdout_subject_elpds


def test_non_integer_parent_uses_marginal_spoken_likelihood():
    analysis_df = pd.DataFrame(
        {
            "subject_code": [0],
            "understood": [100.5],
            "spoken": [25],
        },
        index=[42],
    )
    posterior = xr.Dataset(
        {
            "p_u_obs": (("chain", "draw", "obs_id"), [[[0.4]]]),
            "p_s_obs": (("chain", "draw", "obs_id"), [[[0.2]]]),
            "q_obs": (("chain", "draw", "obs_id"), [[[0.9]]]),
            "kappa_u_obs": (("chain", "draw", "obs_id"), [[[20.0]]]),
            "kappa_s_obs": (("chain", "draw", "obs_id"), [[[15.0]]]),
        }
    )
    trace = xr.DataTree.from_dict({"posterior": posterior})

    actual = holdout_subject_elpds(analysis_df, trace, np.array([0]))[0]
    expected = betabinom.logpmf(100, N_TRIALS, 0.4 * 20.0, 0.6 * 20.0)
    expected += betabinom.logpmf(25, N_TRIALS, 0.2 * 15.0, 0.8 * 15.0)

    assert actual == pytest.approx(expected)

def test_later_speech_only_visits_do_not_score_as_perfect_comprehension():
    frame = pd.DataFrame({"subject_code": [1, 1, 2], "understood": [4, np.nan, 3],
                          "spoken": [2, 4, 1]})
    draws = {name: (("chain", "draw", "obs_id"), np.full((1, 2, 3), value))
             for name, value in {"p_u_obs": .3, "p_s_obs": .2, "q_obs": .5,
                                 "kappa_u_obs": 10., "kappa_s_obs": 9.}.items()}
    trace = xr.DataTree.from_dict({"posterior": xr.Dataset(draws)})
    scores = holdout_subject_elpds(frame, trace, np.array([1, 2]),
                                   row_mask=np.array([False, True, True]),
                                   outcomes=("understood",))
    assert set(scores) == {2}
    assert scores[2] == pytest.approx(betabinom.logpmf(3, N_TRIALS, 3., 7.))


def test_later_wave_writes_joint_scores_when_no_child_has_later_comprehension(tmp_path, monkeypatch):
    # Only one child returns, and only speech is recorded on that visit.
    frame = pd.DataFrame({
        "subject_code": [0, 0, 1], "study_code": [0, 0, 0], "age": [18, 24, 18],
        "understood": [12, np.nan, 15], "spoken": [4, 7, 6],
    })
    values = {"p_u_obs": .3, "p_s_obs": .2, "q_obs": .5, "kappa_u_obs": 10., "kappa_s_obs": 9.}
    posterior = xr.Dataset({
        name: (("chain", "draw", "obs_id"), np.full((1, 2, len(frame)), value))
        for name, value in values.items()
    })
    trace = xr.DataTree.from_dict({"posterior": posterior})
    monkeypatch.setattr(_MODULE, "OUT_DIR", str(tmp_path))
    monkeypatch.setattr(_MODULE, "load_analysis_frame", lambda: frame)
    monkeypatch.setattr(_MODULE, "fit_fold", lambda *args: (trace, len(frame), _fold_gate_payload()))
    monkeypatch.setattr(_MODULE, "source_data_hash", lambda _: "test-pool")
    _MODULE.main(K=2, models=("VG07", "VG08"), holdout_unit="later-waves")

    def read(name):
        return pd.read_csv(tmp_path / f"kfold_loso_{name}.csv")

    joint = read("subject_elpds")
    assert joint["subject_code"].tolist() == [0]
    expected = betabinom.logpmf(7, N_TRIALS, .2 * 9., .8 * 9.)
    np.testing.assert_allclose(joint[["VG07", "VG08"]], expected)
    joint_summary = read("summary")
    assert joint_summary["n_subjects"].eq(1).all()
    assert joint_summary["se"].isna().all()
    np.testing.assert_allclose(joint_summary["elpd_loso"], expected)
    pair = read("compare").iloc[0]
    assert pair["n_subjects"] == 1 and pair["elpd_diff_b_minus_a"] == pytest.approx(0)
    assert pd.isna(pair["dse_paired"]) and pd.isna(pair["diff_over_dse"])

    understood = read("understood_elpds")
    assert understood.empty and list(understood) == ["subject_code", "VG07", "VG08"]
    summary = read("understood_summary")
    assert set(summary["model"]) == {"VG07", "VG08"} and summary["n_subjects"].eq(0).all()
    assert summary[["elpd_loso", "mean_elpd_per_subject", "se"]].isna().all().all()
    pair = read("understood_compare").iloc[0]
    assert pair["n_subjects"] == 0
    assert pair[["elpd_diff_b_minus_a", "dse_paired", "diff_over_dse"]].isna().all()


def test_runs_with_their_own_files_keep_their_own_manifest_entries(tmp_path, monkeypatch):
    """A suffixed run must not unclaim another run's files, and a rerun must not
    leave a stale claim on the files it rewrote."""
    frame = pd.DataFrame({
        "subject_code": [0, 1], "study_code": [0, 0], "age": [18, 24],
        "understood": [12, 15], "spoken": [4, 6],
    })
    values = {"p_u_obs": .3, "p_s_obs": .2, "q_obs": .5, "kappa_u_obs": 10., "kappa_s_obs": 9.}
    trace = xr.DataTree.from_dict({"posterior": xr.Dataset({
        name: (("chain", "draw", "obs_id"), np.full((1, 2, len(frame)), value))
        for name, value in values.items()
    })})
    monkeypatch.setattr(_MODULE, "OUT_DIR", str(tmp_path))
    monkeypatch.setattr(_MODULE, "load_analysis_frame", lambda: frame)
    monkeypatch.setattr(_MODULE, "fit_fold", lambda *args: (trace, len(frame), _fold_gate_payload()))
    monkeypatch.setattr(_MODULE, "source_data_hash", lambda _: "test-pool")

    _MODULE.main(K=2, models=("VG20",), suffix="_a")
    _MODULE.main(K=2, models=("VG10",), suffix="_b")
    _MODULE.main(K=2, models=("VG07", "VG08"), suffix="_a")

    errors, _ = validate_comparison_manifest(
        str(tmp_path), str(tmp_path), current_source_data_hash="test-pool",
        require_publication=True,
    )
    assert not [e for e in errors if "not claimed" in e or "changed after generation" in e]
    assert {p.name for p in tmp_path.glob("*.csv")} == {
        f"kfold_loso_{table}{suffix}.csv"
        for table in ("subject_elpds", "summary", "compare", "fits")
        for suffix in ("_a", "_b")
    }


def test_small_strata_fill_every_fold():
    # Each child from a different study forms a separate stratum.
    frame = pd.DataFrame({"subject_code": range(8), "study_code": range(8), "age": 24})
    folds, _ = _MODULE.stratified_subject_folds(frame, K=3)
    assert sorted(map(len, folds)) == [2, 3, 3]
    assert sorted(np.concatenate(folds)) == list(range(8))
    with pytest.raises(ValueError, match="between 2 and 8"):
        _MODULE.stratified_subject_folds(frame, K=9)


# --- Per-fold convergence diagnostics (issue #266, finding 7c) -----------------


def _fold_gate_payload(**overrides):
    """A payload in the shape ``write_diagnostics_summary`` returns."""
    payload = {
        "passed": True,
        "checks": {
            "rhat": True,
            "ess": True,
            "divergences": True,
            "bfmi": True,
            "diagnostics_assessable": True,
        },
        "divergences": 0,
        "max_rhat": 1.004,
        "min_ess": 1500.0,
        "bfmi_per_chain": [0.9, 0.85],
        "rhat_failing": [],
        "ess_failing": [],
        "unassessable_parameters": [],
        "thresholds": {"rhat_max": 1.01, "ess_threshold": 400, "bfmi_threshold": 0.3},
    }
    payload.update(overrides)
    return payload


def _record(model_short, fold, passed):
    return _MODULE.FoldFitRecord(
        model_short=model_short,
        fold=fold,
        n_holdout_subjects=1,
        n_holdout_obs_u=1,
        n_holdout_obs_s=1,
        wall_seconds=0.1,
        **_MODULE.fold_gate_fields(_fold_gate_payload(passed=passed)),
    )


def test_fit_fold_runs_the_canonical_diagnostics_scan(monkeypatch, tmp_path):
    """The scan the fold fit must run, patched where the fit now lives.

    The mechanics moved to :mod:`vocab_growth.fold_fits` when a second script
    needed the same fold fit under a different holdout rule, so the stand-ins go
    on that module; ``KFOLD_TMP_DIR`` stays here, because where the fold writes
    is still this script's choice and is passed in.

    The prior and build stages are no longer named on ``fold_fits``: they come
    from the definition's own engine, so that a joint model's fold is built by
    the joint builder. The stand-in is therefore an engine rather than two
    functions.
    """
    from vocab_growth import fold_fits

    canned = _fold_gate_payload()
    calls = {}

    monkeypatch.setattr(_MODULE, "KFOLD_TMP_DIR", str(tmp_path))

    def fake_build(context, definition):
        context.set_model(object(), {})

    class _StubEngine:
        name = "stub"

        def resolve(self, stage):
            return {"priors": lambda context, definition: None, "build": fake_build}[
                stage
            ]

    monkeypatch.setattr(
        fold_fits, "engine_for_definition", lambda definition: _StubEngine()
    )

    sentinel_trace = object()

    def fake_sample(context, **kwargs):
        context.set_trace(sentinel_trace)

    monkeypatch.setattr(fold_fits, "sample", fake_sample)
    monkeypatch.setattr(
        fold_fits, "diagnostics_var_names", lambda model: (["eta"], ["eta", "delta"])
    )

    def fake_write(trace, output_dir, var_names=None):
        calls["trace"] = trace
        calls["output_dir"] = output_dir
        calls["var_names"] = var_names
        return canned

    monkeypatch.setattr(
        fold_fits.shared_diagnostics, "write_diagnostics_summary", fake_write
    )

    analysis_df = pd.DataFrame(
        {"age": [24.0, 30.0], "understood": [100.0, 200.0], "spoken": [10.0, 20.0]}
    )
    sampling_cfg = _MODULE.sampling.get_sampling_configuration("test")
    trace, n, gate = _MODULE.fit_fold(
        _MODULE.AVAILABLE["VG07"], analysis_df, sampling_cfg, "VG07_fold0"
    )

    assert trace is sentinel_trace
    assert n == 2
    # The payload is returned to the caller: the fold directory is deleted when
    # the next fold reuses it, so the JSON written into it is transient.
    assert gate is canned
    assert calls["trace"] is sentinel_trace
    # The scan covers the gate set (every free RV element-wise), not merely the
    # scalar summary set.
    assert calls["var_names"] == ["eta", "delta"]
    assert str(calls["output_dir"]).startswith(str(tmp_path))


def test_fold_fit_record_carries_the_gate_verdict_into_the_fits_csv(tmp_path):
    gate = _fold_gate_payload(
        passed=False,
        checks={
            "rhat": True,
            "ess": True,
            "divergences": False,
            "bfmi": False,
            "diagnostics_assessable": True,
        },
        divergences=7,
        max_rhat=1.006,
        min_ess=900.0,
    )
    record = _MODULE.FoldFitRecord(
        model_short="VG07",
        fold=0,
        n_holdout_subjects=10,
        n_holdout_obs_u=20,
        n_holdout_obs_s=18,
        wall_seconds=1.5,
        **_MODULE.fold_gate_fields(gate),
    )
    assert record.passed is False
    assert record.max_rhat == 1.006
    assert record.min_ess == 900.0
    assert record.divergences == 7
    assert record.bfmi_ok is False

    fit_df = pd.DataFrame([record.__dict__])
    out = tmp_path / "kfold_loso_fits.csv"
    fit_df.to_csv(out, index=False)
    written = pd.read_csv(out)
    for column in ("passed", "max_rhat", "min_ess", "divergences", "bfmi_ok"):
        assert column in written.columns
    assert bool(written.loc[0, "passed"]) is False


def test_unconverged_folds_flag_rows_rather_than_dropping_them():
    records = [
        _record("VG07", 0, True),
        _record("VG07", 1, True),
        _record("VG08", 0, True),
        _record("VG08", 1, False),
    ]
    flags = _MODULE.model_convergence_flags(records)
    assert flags == {"VG07": True, "VG08": False}

    elpd_df = pd.DataFrame(
        {"VG07": [-10.0, -12.0, -9.0], "VG08": [-11.0, -12.5, -9.5]},
        index=pd.Index([0, 1, 2], name="subject_code"),
    )
    summary = _MODULE.summarise_models(elpd_df, ("VG07", "VG08"), flags)
    assert "all_folds_converged" in summary.columns
    by_model = summary.set_index("model")["all_folds_converged"]
    assert bool(by_model["VG07"]) is True
    assert bool(by_model["VG08"]) is False
    # The flagged model's elpd row is still present, not dropped.
    assert set(summary["model"]) == {"VG07", "VG08"}

    pair = _MODULE.pairwise_compare(elpd_df, ("VG07", "VG08"), flags)
    assert len(pair) == 1
    assert pair.loc[0, "model_a"] == "VG07"
    assert pair.loc[0, "model_b"] == "VG08"
    # A comparison involving the unconverged model is flagged, not dropped.
    assert bool(pair.loc[0, "all_folds_converged"]) is False


def test_the_fold_frame_carries_sex_for_the_models_that_read_it(require_prepared_data):
    """VG20 carries the sex covariate from 2026-09-13; its build refuses a frame without it."""
    from vocab_growth.models.definitions import VG20
    from vocab_growth.models.observation_arrays import sex_contrast_codes
    from vocab_growth.models.sex_covariate import sex_effect_sigma

    frame = _MODULE.load_analysis_frame()
    assert sex_effect_sigma(VG20) is not None
    codes = sex_contrast_codes(frame, allow_unknown=True)
    assert set(np.unique(codes)) == {-0.5, 0.0, 0.5}


def test_a_comparison_across_the_sex_covariate_says_so():
    from vocab_growth.models.definitions import VG10, VG20, VG22

    assert _MODULE.sex_covariate_mismatch([("VG10", VG10), ("VG22", VG22)]) is None
    message = _MODULE.sex_covariate_mismatch([("VG20", VG20), ("VG22", VG22)])
    assert message is not None
    assert "VG20 carry it; VG22 do not" in message
