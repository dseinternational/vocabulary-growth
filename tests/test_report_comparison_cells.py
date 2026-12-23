# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check the report cells every model page shares for comparisons and parameters.

Synthetic files stand in for the comparison outputs; no fit is needed.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

from vocab_growth import report_cells
from vocab_growth.glossary import GLOSSARY, MODEL_TERMS, render_model_glossary
from vocab_growth.models.catalogue import CATALOGUE

MODELS = Path(__file__).parents[1] / "docs" / "models"


def _page(tmp_path: Path) -> Path:
    """A fit directory placed where its comparisons are two levels up."""
    page = tmp_path / "models" / "VG20-fit"
    page.mkdir(parents=True)
    return page


def _write(root: Path, name: str, rows: list[dict]) -> None:
    path = root / "comparisons" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _robustness_row(variant: str, **values) -> dict:
    return {
        "variant": variant,
        "status": "compared",
        "n_within_ci": 40,
        "n_checked": 41,
        "max_abs_delta": 12.25,
        "quantities_outside_ci": "tau_subj_q",
        "verdict": "sensitive: tau_subj_q",
        "baseline_fit_utc": "2026-12-13",
        "variant_fit_utc": "2026-12-14",
        **values,
    }


def _table_rows(text: str) -> list[list[str]]:
    return [
        [cell.strip() for cell in re.split(r"(?<!\\)\|", line)[1:-1]]
        for line in text.splitlines()
        if line.startswith("|")
    ]


# -- Sensitivity ----------------------------------------------------------------


def test_robustness_matrix_shows_the_comparison_and_its_reading(tmp_path, capsys):
    _write(
        tmp_path,
        "sensitivity/robustness_matrix_vg20.csv",
        [_robustness_row("paired-only"), _robustness_row("eta-flat", verdict="a | b")],
    )

    assert report_cells.render_robustness_matrix("VG20", directory=str(_page(tmp_path))) is None

    out = capsys.readouterr().out
    header, _rule, first, second = _table_rows(out)
    assert header[:2] == ["variant", "status"]
    assert first[header.index("verdict")] == "sensitive: tau_subj_q"
    assert first[header.index("max_abs_delta")] == "12.2"
    assert len(second) == len(header), "a pipe in a cell must not add a column"
    assert "at least one checked estimate fell outside" in out


def test_robustness_matrix_names_the_largest_change_when_the_file_records_it(tmp_path, capsys):
    page = _page(tmp_path)
    name = "sensitivity/robustness_matrix_vg20.csv"
    _write(tmp_path, name, [_robustness_row("a")])
    report_cells.render_robustness_matrix("VG20", directory=str(page))
    assert "max_abs_delta_quantity" not in _table_rows(capsys.readouterr().out)[0]

    _write(tmp_path, name, [_robustness_row("a", max_abs_delta_quantity="Ey_s at 48 months")])
    report_cells.render_robustness_matrix("VG20", directory=str(page))
    header, _rule, row = _table_rows(capsys.readouterr().out)
    assert row[header.index("max_abs_delta_quantity")] == "Ey_s at 48 months"


def test_a_page_without_comparisons_says_so(tmp_path, capsys):
    page = str(_page(tmp_path))
    report_cells.render_robustness_matrix("VG20", directory=page)
    report_cells.render_recovery_matrix("VG20", directory=page)
    out = capsys.readouterr().out
    assert "no robustness matrix is available" in out
    assert "No parameter-recovery comparison is available" in out
    assert not _table_rows(out)


# -- Recovery -------------------------------------------------------------------


def _recovery(tmp_path: Path) -> Path:
    page = _page(tmp_path)
    _write(
        tmp_path,
        "recovery/recovery_matrix_vg23.csv",
        [
            {"replicate": "r01", "converged": True, "n_targets": 90, "verdict": "ok"},
            {"replicate": "r02", "converged": False, "n_targets": 90, "verdict": "no"},
            {"replicate": "POOLED", "converged": True, "n_targets": 90, "verdict": "ok"},
        ],
    )
    for replicate, truth in (("r01", 0.138), ("r02", 0.121), ("r03", 0.999)):
        _write(
            tmp_path,
            f"recovery/recovery_vg23_{replicate}.csv",
            [
                {"quantity": "rho_uq", "truth": truth, "posterior_median": 0.17},
                {"quantity": "eta_u", "truth": 0.5, "posterior_median": 0.5},
            ],
        )
    return page


def test_recovery_detail_follows_the_replicates_the_matrix_scored(tmp_path, capsys):
    """r03 was left by an earlier run, so its file is not a current result."""
    report_cells.render_recovery_matrix(
        "VG23", quantities=("rho_uq",), directory=str(_recovery(tmp_path))
    )
    out = capsys.readouterr().out
    detail = [row for row in _table_rows(out) if "rho_uq" in row]
    assert [row[0] for row in detail] == ["r01", "r02"]
    assert [row[1] for row in detail] == ["True", "False"]
    assert "eta_u" not in out
    assert "0.999" not in out


def test_recovery_without_named_quantities_prints_only_the_matrix(tmp_path, capsys):
    report_cells.render_recovery_matrix("VG23", directory=str(_recovery(tmp_path)))
    out = capsys.readouterr().out
    assert [row[0] for row in _table_rows(out)][2:] == ["r01", "r02", "POOLED"]


# -- Named parameters -----------------------------------------------------------


def _diagnostics(tmp_path: Path, **intervals: tuple[float, float]) -> str:
    pd.DataFrame(
        {
            name: {
                "mean": (low + high) / 2,
                "sd": 0.02,
                "eti89_lb": low,
                "eti89_ub": high,
                "ess_bulk": 4321.0,
                "r_hat": 1.001,
            }
            for name, (low, high) in intervals.items()
        }
    ).T.to_csv(tmp_path / "diagnostics.csv")
    return str(tmp_path)


def test_parameter_rows_print_only_what_the_fit_sampled(tmp_path, capsys):
    directory = _diagnostics(tmp_path, rho_uq=(0.09, 0.16))
    report_cells.render_parameter_rows({"rho_uq": "Rho", "beta": "Beta"}, directory=directory)
    _header, _rule, *rows = _table_rows(capsys.readouterr().out)
    assert rows == [["Rho (`rho_uq`)", "0.125", "0.020", "0.090 to 0.160", "4,321", "1.001"]]

    report_cells.render_parameter_rows({"beta": "Beta"}, directory=directory)
    assert "no row for `beta`" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("interval", "side", "phrase"),
    [
        ((0.09, 0.16), "above", "entirely **above** zero"),
        ((-0.3, -0.1), "below", "entirely **below** zero"),
        ((-0.1, 0.2), "spans", "independence that VG21 assumes"),
    ],
)
def test_child_correlation_reading_follows_its_interval(tmp_path, capsys, interval, side, phrase):
    directory = _diagnostics(tmp_path, rho_uq=interval)
    assert report_cells.interval_side("rho_uq", directory=directory) == side
    report_cells.render_child_correlation("VG21", directory=directory)
    assert phrase in capsys.readouterr().out


def test_a_fit_without_the_parameter_gets_no_reading(tmp_path, capsys):
    assert report_cells.interval_side("rho_uq", directory=str(tmp_path)) is None
    report_cells.render_child_correlation("VG21", directory=str(tmp_path))
    assert "interval" not in capsys.readouterr().out


# -- Glossary -------------------------------------------------------------------


@pytest.mark.parametrize("model_key", sorted(CATALOGUE))
def test_every_registered_model_has_a_glossary_of_defined_terms(model_key, capsys):
    render_model_glossary(model_key.upper())
    out = capsys.readouterr().out
    assert MODEL_TERMS[model_key] <= set(GLOSSARY)
    assert all(term in out for term in MODEL_TERMS[model_key])


# -- Pages ----------------------------------------------------------------------


def _calls(model_key: str, function: str) -> list[str]:
    """The model named in each call a page makes to ``function``."""
    page = (MODELS / model_key / "index.qmd").read_text(encoding="utf-8")
    return re.findall(rf"^{function}\(\s*[\"'](\w+)[\"']", page, flags=re.M)


@pytest.mark.parametrize("model_key", sorted(CATALOGUE))
@pytest.mark.parametrize(
    "function",
    ["render_model_glossary", "render_robustness_matrix", "render_recovery_matrix"],
)
def test_a_page_asks_for_its_own_model(model_key, function):
    named = _calls(model_key, function)
    assert set(named) <= {model_key.upper()}
    if function == "render_model_glossary" or CATALOGUE[model_key].role.publication_required:
        assert len(named) == 1, f"{model_key} should call {function} once"
