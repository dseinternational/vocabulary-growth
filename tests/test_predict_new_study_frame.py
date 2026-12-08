# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""A frame with no spoken count is read for comprehension alone, or refused."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO = Path(__file__).resolve().parents[1]


def _script(name: str):
    path = REPO / "scripts" / name
    spec = importlib.util.spec_from_file_location("frame_test_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pns = _script("predict_new_study.py")


def _write(tmp_path: Path, rows: dict) -> str:
    path = tmp_path / "frame.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


PRODUCED_ONLY = {
    "subject_id": ["a", "a", "b", "c"],
    "timepoint": ["t1", "t2", "t1", "t1"],
    "age": [18, 30, 20, 22],
    "understood": [100, 250, 400, 50],
    "produced": [5, 60, 10, 2],
    "survey_vocab_max": [396, 396, 396, 396],
}


def test_a_frame_without_spoken_counts_is_refused_by_default(tmp_path):
    with pytest.raises(ValueError, match="no spoken count"):
        pns.load_frame(_write(tmp_path, PRODUCED_ONLY))


def test_a_frame_without_spoken_counts_is_read_for_comprehension(tmp_path):
    frame, counts = pns.load_frame(_write(tmp_path, PRODUCED_ONLY), require_spoken=False)

    assert "spoken" not in frame, "a produced union must never be readable as speech"
    assert frame["understood"].tolist() == [100, 250, 50]
    assert counts["rows_dropped_exceeding_form"] == 1
    assert counts["rows_scored"] == 3
    assert counts["outcomes_scored"] == ["understood"]


def test_an_all_missing_spoken_column_counts_as_no_spoken_count(tmp_path):
    rows = {**PRODUCED_ONLY, "spoken": [None] * 4}

    frame, counts = pns.load_frame(_write(tmp_path, rows), require_spoken=False)

    assert "spoken" not in frame
    assert counts["rows_scored"] == 3


def test_a_frame_with_spoken_counts_is_read_as_before(tmp_path):
    rows = {**PRODUCED_ONLY, "spoken": [5, None, 10, 2]}

    frame, counts = pns.load_frame(_write(tmp_path, rows))
    assert frame["spoken"].tolist() == [5, 2]
    assert counts["rows_dropped_missing_outcome"] == 1
    assert counts["outcomes_scored"] == ["understood", "spoken"]

    frame, counts = pns.load_frame(_write(tmp_path, rows), require_spoken=False)
    assert "spoken" not in frame
    assert frame["understood"].tolist() == [100, 250, 50]
    assert counts["rows_dropped_missing_outcome"] == 0


def test_us03_is_read_for_comprehension_only():
    """us_03's expressive count is spoken and signed words together (#415 item 2.5)."""
    path = str(REPO / "data" / "vocab_data_us_03.csv")
    with pytest.raises(ValueError, match="no spoken count"):
        pns.load_frame(path)

    frame, counts = pns.load_frame(path, require_spoken=False)

    assert "spoken" not in frame
    assert set(frame["timepoint"]) == {"t1", "t2"}, "the visit profile needs both visits"
    assert counts["rows_scored"] == len(frame) > 0

def test_missing_comprehension_has_its_own_exclusion_count(tmp_path):
    rows = {**PRODUCED_ONLY, "understood": [None, 250, 400, 50]}
    _, counts = pns.load_frame(_write(tmp_path, rows), require_spoken=False)
    assert counts["rows_dropped_exceeding_form"] == 1
    assert counts["rows_dropped_missing_outcome"] == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [({"spoken": [101, 100, 80, 20]}, "exceed the understood"),
     ({"spoken": [1.5, 100, 80, 20]}, "non-integral"),
     ({"subject_id": [None, "a", "b", "c"]}, "subject ID")],
)
def test_invalid_counts_and_subject_ids_cannot_be_scored(tmp_path, change, message):
    rows = {**PRODUCED_ONLY, "spoken": [10, 10, 80, 20], **change}
    with pytest.raises(ValueError, match=message):
        pns.load_frame(_write(tmp_path, rows))


def test_sex_effect_is_aligned_to_posterior_draw_and_child(tmp_path):
    frame, _ = pns.load_frame(
        _write(tmp_path, {**PRODUCED_ONLY, "sex": ["F", None, "M", "M"]}), require_spoken=False
    )
    post = xr.Dataset({
        "f_u_plot": (("chain", "draw", "age"), np.zeros((1, 2, 2))),
        "beta_sex_u": (("chain", "draw"), [[2., 4.]]),
    })
    curves = pns._curve_draws(post, [18, 30], frame, [1, 0], {"f": "f_u_plot"}, "f")
    np.testing.assert_array_equal(curves, [[2, 2, -2], [1, 1, -1]])


def test_external_prediction_stays_within_implemented_likelihoods_and_age_grid():
    assert pns.supports_new_study_prediction(pns.MODEL_REGISTRY["vg20"])
    for model in ["vg01", "vg14", "vg15", "vg16"]:
        assert not pns.supports_new_study_prediction(pns.MODEL_REGISTRY[model])
    with pytest.raises(ValueError, match="fitted grid"):
        pns._interp_draws([12, 36], np.array([[0.3, 0.7]]), np.array([45]))


def test_single_outcome_child_variation_is_kept():
    post = xr.Dataset({"tau_subject": (("chain", "draw"), [[2.]])})
    kind = pns.child_structure(post, pns.MODEL_REGISTRY["vg12"])
    draws = pns.draw_child_params(post, pns.MODEL_REGISTRY["vg12"], kind, [0],
                                  np.random.default_rng(30), (1, 10000))
    assert draws[0, :, 0].std() == pytest.approx(2, abs=.05)

def test_visit_pairs_need_distinct_timepoints_in_chronological_order():
    frame = pd.DataFrame({"subject_id": ["a", "a", "b", "b", "c", "c", "d", "d"],
                          "timepoint": ["t1", "t1", "t2", "t1", "t1", "t2", "t2", "t1"],
                          "age": [12, 18, 11, 18, 11, 18, 16, 16]})
    pairs = pns.paired_visits(frame)
    assert pairs["subject_id"].tolist() == ["c", "c", "d", "d"]
    assert pairs["timepoint"].tolist() == ["t1", "t2", "t1", "t2"]

def test_one_shared_study_effect_and_reference_count_limit(tmp_path):
    with pytest.raises(ValueError, match="one study"):
        pns.load_frame(_write(tmp_path, {**PRODUCED_ONLY, "study": ["A", "B", "A", "A"]}),
                       require_spoken=False)
    larger_form = {**PRODUCED_ONLY, "survey_vocab_max": [900] * 4, "understood": [850, 250, 400, 50]}
    with pytest.raises(ValueError, match="n_trials"):
        pns.load_frame(_write(tmp_path, larger_form), require_spoken=False, n_trials=810)
    frame, _ = pns.load_frame(_write(tmp_path, PRODUCED_ONLY), require_spoken=False, n_trials=810)
    assert frame["understood"].tolist() == [100, 250, 50]


def _flat_test_trace():
    curves = {name: (("chain", "draw", "age"), np.full((1, 2, 2), value)) for name, value in
              {"f_u_plot": 0., "h_plot": 0., "kappa_u_plot": 20., "kappa_s_plot": 20.}.items()}
    return xr.Dataset(curves)


def test_rerun_without_visit_pairs_removes_old_paired_scores(tmp_path, monkeypatch):
    checks = _script("predict_new_study_checks.py")
    output = Path(checks._out_dir(str(tmp_path), "sample"))
    stems = ["oos_within_child", "oos_within_child_coverage", "oos_within_child_lpd"]
    old = [output / f"{stem}_vg20.csv" for stem in stems]
    summary = output / "oos_lpd_comparison.csv"
    for path in [*old, summary]:
        path.write_text("obsolete")
    frame = _write(tmp_path, {"subject_id": ["a"], "age": [24], "understood": [3], "spoken": [1],
                              "survey_vocab_max": [396]})
    monkeypatch.setattr(sys, "argv", ["predict_new_study.py", "--frame", frame, "--label", "sample"])
    monkeypatch.setattr(pns, "set_output_root", lambda *args: None)
    monkeypatch.setattr(pns, "output_root", lambda: str(tmp_path))
    monkeypatch.setattr(pns, "load_posterior", lambda *args, **kwargs: (
        str(tmp_path), _flat_test_trace(), np.array([12., 36.]), 2
    ))
    pns.main()
    assert all(not path.exists() for path in old)
    checks.run_collate(SimpleNamespace(label="sample", reference="vg20"), str(tmp_path))
    assert not summary.exists()
    assert (output / "oos_model_comparison.csv").exists()


def test_null_replicate_without_any_understood_words_has_no_ratio_estimate(tmp_path, monkeypatch):
    checks = _script("predict_new_study_checks.py")
    frame = _write(tmp_path, {"subject_id": ["a"], "age": [24], "understood": [0], "spoken": [0],
                              "survey_vocab_max": [396]})
    args = SimpleNamespace(frame=frame, model="vg20", label="floor", draws=2, profile_draws=2,
                           bands=["20-30"], max_age=None, seed=1, reps=1, part=None)
    monkeypatch.setattr(checks.pns, "load_posterior", lambda *args: (
        str(tmp_path), _flat_test_trace(), np.array([12., 36.]), 2
    ))
    monkeypatch.setattr(checks, "simulate_study", lambda post, grid, study, *args: (study, 0., 0., 0))
    monkeypatch.setattr(checks, "_write_manifest", lambda *args: None)
    checks.run_null(args, str(tmp_path))
    result = pd.read_csv(tmp_path / "comparisons" / "oos" / "floor" / "oos_null_vg20.csv")
    assert np.isfinite(result.loc[0, "estimated_offset_u"])
    assert np.isnan(result.loc[0, "estimated_offset_q"])
