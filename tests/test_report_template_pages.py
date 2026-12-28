# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check that each model page asks for what its own model and engine provide.

The pages are read and their shared cells called without a fit or a render.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pandas as pd
import pytest

from vocab_growth import report_cells
from vocab_growth.models.catalogue import CATALOGUE

DOCS = Path(__file__).parents[1] / "docs"
MODELS = DOCS / "models"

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
def test_fit_evidence_is_present_once_and_visible(model_key):
    """Check the expanded report, including pages without reading-route links."""
    text = _page(model_key)
    visible = re.sub(r"<details>.*?</details>", "", text, flags=re.S)
    for call in (
        "render_sampling_banner", "render_priors_table", "render_frame_composition",
        "render_convergence_caveats", "render_diagnostic_verdict", "style_diagnostics_table",
        "render_prior_posterior_contraction", "render_headline_quantities",
        "render_calibration_section", "render_loo_section",
    ):
        assert text.count(f"{call}(") == visible.count(f"{call}(") == 1, call

    sections = re.findall(r"^## .*?\{#sec-([\w-]+)\}", visible, re.M)
    expected = [
        "priors", "prior-predictive", "frame", "diagnostics", "findings", "predictions",
        "ppc", "monthly", "calibration", "loo", "limits",
    ]
    assert [section for section in sections if section in expected] == expected
    assert "](prior_samples" in visible
    ppc = visible.split("{#sec-ppc}")[1].split("{#sec-monthly}")[0]
    if CATALOGUE[model_key].engine.name == "joint":
        assert "four_cell_ppc_by_source.png" in ppc
        assert "nz01_produced_cell_ppc.png" in ppc
    else:
        for outcome in ENGINE_OUTCOMES[CATALOGUE[model_key].engine.name]:
            suffix = "" if outcome is None else f"_{outcome}"
            assert f'ppc_count_distribution_gallery("posterior_predictive_count_distributions{suffix}")' in ppc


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


#: The reading role each catalogue role gives a page.
READING_ROLES = {
    "model-of-record": "record",
    "td-reference": "reference",
    "unclassified": "candidate",
    "development-step": "development",
    "superseded": "superseded",
}


def _routes_call(model_key: str) -> ast.Call:
    """The page's one call to ``render_reading_routes``."""
    calls = re.findall(r"^render_reading_routes\(.*\)$", _page(model_key), flags=re.M)
    assert len(calls) == 1
    call = ast.parse(calls[0], mode="eval").body
    assert isinstance(call, ast.Call)
    return call


@pytest.mark.parametrize("model_key", sorted(CATALOGUE))
def test_a_page_is_routed_by_its_catalogue_role(model_key):
    role = ast.literal_eval(_routes_call(model_key).args[0])
    assert role == READING_ROLES[CATALOGUE[model_key].role.value]


@pytest.mark.parametrize("model_key", sorted(CATALOGUE))
def test_the_reading_routes_link_to_sections_the_page_has(model_key, capsys):
    call = _routes_call(model_key)
    report_cells.render_reading_routes(
        *(ast.literal_eval(argument) for argument in call.args),
        **{str(k.arg): ast.literal_eval(k.value) for k in call.keywords},
    )
    linked = set(re.findall(r"\]\(#([\w-]+)\)", capsys.readouterr().out))

    text = _page(model_key)
    if "render_family_notes()" in text:
        report_cells.render_family_notes()
        text += capsys.readouterr().out
    assert linked <= set(re.findall(r"\{#([\w-]+)", text))


@pytest.mark.parametrize(
    "path", sorted(DOCS.rglob("*.qmd")), ids=lambda path: str(path.relative_to(DOCS))
)
def test_every_div_a_page_opens_is_closed(path):
    """An open callout swallows the rest of the page, headings included."""
    prose = re.sub(r"^```.*?^```\s*$", "", path.read_text(encoding="utf-8"), flags=re.M | re.S)
    depth = 0
    for line in prose.splitlines():
        if re.match(r":{3,}\s*$", line):
            depth -= 1
        elif re.match(r":{3,}\s*\S", line):
            depth += 1
        assert depth >= 0, f"a div is closed that was never opened: {line!r}"
        assert not (depth and re.match(r"## .*\{#sec-", line)), f"inside an open div: {line!r}"
    assert depth == 0
