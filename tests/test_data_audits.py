# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Descriptive summaries and audits must count every row and report failures."""

import importlib.util
import os
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from vocab_growth import cross_tab_sources, data_utils, descriptive

requires_real_db = pytest.mark.skipif(
    not os.path.exists(data_utils.VOCABULARY_DATA_PATH),
    reason="prepared vocabulary DuckDB not available (run scripts/prepare_data.py)",
)


def _script(name: str):
    path = Path(__file__).parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_audit_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _pool(ages) -> pd.DataFrame:
    return pd.DataFrame({
        "study": "a", "subject_id": range(len(ages)), "age": ages,
        "understood": 1.0, "spoken": 1.0, "signed": np.nan,
    })


@pytest.mark.parametrize("oldest", [115, 119, 120, 121, 126])
def test_coverage_tables_count_the_oldest_child(oldest):
    frame = _pool([8, 12, 60, oldest])
    bands = _script("pool_descriptives").coverage_bands(frame)
    assert bands["administrations"].sum() == len(frame)
    assert bands["age_lo"].iloc[-1] <= oldest < bands["age_hi"].iloc[-1]

    pivot = _script("data_coverage")._make_pivot(frame, "spoken")
    assert pivot.loc["TOTAL", "total"] == len(frame)


@pytest.mark.parametrize(("lo", "hi"), [(8, 72), (12, 72), (8, 115), (8, 30), (9, 25)])
@pytest.mark.parametrize("width", [3, 6])
def test_age_bins_count_every_observation_once(lo, hi, width):
    ages = np.arange(lo, hi + 1)
    obs = pd.DataFrame({"age": ages, "spoken": ages.astype(float)})
    summary = descriptive._binned_outcome_summary(obs, "spoken", lo, hi, width, 1)

    assert summary["n"].sum() == len(ages)
    # Completed months 12 to 17 lie between 12 and 18 months, so their bin is
    # centred on 15. Only the last bin also takes its upper edge.
    lower = summary["age_mid"] - width / 2
    for low, mean in zip(lower.iloc[1:-1], summary["mean"].iloc[1:-1], strict=True):
        assert mean == low + (width - 1) / 2
    assert summary["age_mid"].iloc[-1] - width / 2 <= hi <= summary["age_mid"].iloc[-1] + width / 2


@requires_real_db
def test_common_cells_reproduce_the_spoken_and_signed_totals():
    # The view derives the same totals from each source's own columns, so a cell
    # given the wrong name would not match.
    cells = cross_tab_sources.load_within_understood_cells()
    assert set(cells["study"]) == {"uk_02", "uk_07", "es_01"}
    with duckdb.connect(data_utils.VOCABULARY_DATA_PATH, read_only=True) as con:
        view = con.execute(
            "SELECT study, subject_id, age, spoken, signed FROM vocab_combined "
            "WHERE signed IS NOT NULL AND spoken IS NOT NULL"
        ).df()
    keys = ["study", "subject_id", "age", "spoken", "signed"]
    recorded = set(view[keys].itertuples(index=False, name=None))
    assert set(cells[keys].itertuples(index=False, name=None)) <= recorded
    assert (cells[["neither", "sign_only", "speak_only", "both"]] >= 0).all().all()


def test_es01_comparison_group_is_loaded_only_on_request():
    default = cross_tab_sources.load_es01_four_cell()[0]
    comparison = cross_tab_sources.load_es01_four_cell("TD")[0]
    assert set(default["group"]) == {"DS"}
    assert set(comparison["group"]) == {"TD"}


def test_item_difficulty_check_does_not_hide_a_loader_failure(monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("loader regression")

    # Replaced at the source and in the script, which may import it either way.
    monkeypatch.setattr(data_utils, "load_combined_data", broken)
    script = _script("verify_item_difficulty_notes")
    merged = pd.DataFrame({
        "study": ["us_01"], "subject_id": ["a"], "age": [20], "understood": [1.0],
    })
    with pytest.raises(ValueError, match="loader regression"):
        script.check_frame_counts(merged)
