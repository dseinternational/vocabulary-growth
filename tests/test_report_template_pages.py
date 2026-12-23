# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check that each model page asks for what its own model and engine provide.

The pages are read and their shared cells called without a fit or a render.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

from vocab_growth import report_cells
from vocab_growth.models.catalogue import CATALOGUE

MODELS = Path(__file__).parents[1] / "docs" / "models"

#: The outcomes each engine writes a ``posterior_summary`` table for.
ENGINE_OUTCOMES: dict[str, set[str | None]] = {
    "univariate": {None},
    "univariate_re": {None},
    "bivariate": {"u", "s"},
    "bivariate_re": {"u", "s"},
    "trivariate": {"u", "s", "sign"},
    "joint": {"u", "s", "sign"},
}


def page_text(path: Path) -> str:
    """A page's source with its shared includes expanded."""
    return re.sub(
        r"\{\{<\s*include\s+(\S+)\s*>\}\}",
        lambda match: page_text(MODELS / Path(match.group(1)).name),
        path.read_text(encoding="utf-8"),
    )


def _page(model_key: str) -> str:
    return page_text(MODELS / model_key / "index.qmd")


@pytest.mark.parametrize("model_key", sorted(CATALOGUE))
def test_a_page_tabulates_each_outcome_its_engine_writes(model_key, tmp_path, capsys):
    outcomes = ENGINE_OUTCOMES[CATALOGUE[model_key].engine.name]
    for outcome in outcomes:
        suffix = "" if outcome is None else f"_{outcome}"
        pd.DataFrame({"age_months": [18, 24], f"Ey{suffix}_median": [5.0, 20.0]}).to_csv(
            tmp_path / f"posterior_summary{suffix}.csv", index=False
        )

    asked = re.findall(r"^render_expectations_table\((.*)\)$", _page(model_key), flags=re.M)
    assert len(asked) == len(outcomes)
    for argument in asked:
        outcome = None if argument in {"", "None"} else argument.strip("\"'")
        report_cells.render_expectations_table(outcome, directory=str(tmp_path))
        assert "cannot be shown" not in capsys.readouterr().out
