# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""A frame with no spoken count is read for comprehension alone, or refused."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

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

    for require in (True, False):
        frame, counts = pns.load_frame(_write(tmp_path, rows), require_spoken=require)
        assert frame["spoken"].tolist() == [5, 2]
        assert counts["rows_dropped_missing_outcome"] == 1
        assert counts["outcomes_scored"] == ["understood", "spoken"]


def test_us03_is_read_for_comprehension_only():
    """us_03's expressive count is spoken and signed words together (#415 item 2.5)."""
    path = str(REPO / "data" / "vocab_data_us_03.csv")
    with pytest.raises(ValueError, match="no spoken count"):
        pns.load_frame(path)

    frame, counts = pns.load_frame(path, require_spoken=False)

    assert "spoken" not in frame
    assert set(frame["timepoint"]) == {"t1", "t2"}, "the visit profile needs both visits"
    assert counts["rows_scored"] == len(frame) > 0
