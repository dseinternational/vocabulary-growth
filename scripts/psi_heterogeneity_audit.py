# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Audit the between-study heterogeneity in VG15's sign-speech association.

Updates the descriptive checks in
``notes/202608121030-psi-heterogeneity-and-age-invariance.md`` from the source CSVs.
The registered model makes two choices:

1.  ``psi`` carries a **study-level term** (``delta_psi``), because the four
    cross-tab sources disagree about the association by an order of magnitude.
2.  ``psi`` does **not** vary with age. This is a simplifying assumption.
    Study composition and narrow age overlap limit the evidence about age.

Everything here is descriptive: Mantel-Haenszel odds ratios and weighted least
squares on per-administration log odds ratios, computed directly from the four cells. None
of it is the fitted ``psi``, which is a population-conditioned quantity defined
against the model's own r and q. These statistics are diagnostic of heterogeneity
and of confounding, not estimates of the parameter — but they are computed
identically for every source, which is what makes the comparison meaningful.

Run from the repository root:

    python scripts/psi_heterogeneity_audit.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vocab_growth import cross_tab_sources
from vocab_growth.reporting import console, dataframe_table, heading, key_value_table

# Haldane-Anscombe correction: added to every cell before taking a per-child log
# odds ratio, so children with an empty cell still contribute. It changes each
# ratio, with a larger relative effect where counts are small — which is why the very
# youngest / smallest-vocabulary bands below should not be read as point estimates.
HALDANE = 0.5


def mantel_haenszel(df: pd.DataFrame) -> float:
    """Mantel-Haenszel odds ratio with each administration as its own stratum.

    Stratifying by administration avoids pooling cell counts across administrations, which a pooled ratio over
    summed cells does not: a source whose children differ in vocabulary level can
    show a pooled ratio on the wrong side of every individual one.
    """
    total = df["neither"] + df["sign_only"] + df["speak_only"] + df["both"]
    keep = total > 0
    if not keep.any():
        return float("nan")
    numerator = (df["both"][keep] * df["neither"][keep] / total[keep]).sum()
    denominator = (df["sign_only"][keep] * df["speak_only"][keep] / total[keep]).sum()
    return float(numerator / denominator) if denominator else float("nan")


def _log_or_and_weight(df: pd.DataFrame) -> pd.DataFrame:
    """Per-administration log odds ratio and its approximate variance weight."""
    cells = df[["neither", "sign_only", "speak_only", "both"]] + HALDANE
    out = df.copy()
    out["log_or"] = np.log(
        cells["both"] * cells["neither"] / (cells["sign_only"] * cells["speak_only"])
    )
    out["weight"] = 1.0 / (1.0 / cells).sum(axis=1)
    return out[np.isfinite(out["log_or"]) & np.isfinite(out["weight"])]


def _wls(y: np.ndarray, X: np.ndarray, w: np.ndarray, groups):
    """Weighted least squares with child-clustered sandwich standard errors."""
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("Weighted regression design is rank deficient.")
    xtw = X.T @ np.diag(w)
    beta = np.linalg.solve(xtw @ X, xtw @ y)
    resid = y - X @ beta
    ssr = float((w * resid**2).sum())
    dof = len(y) - X.shape[1]
    labels, codes = np.unique(np.asarray(groups), return_inverse=True)
    if len(labels) < 2 or dof <= 0:
        return beta, np.full(X.shape[1], np.nan), ssr
    scores = np.zeros((len(labels), X.shape[1]))
    np.add.at(scores, codes, X * (w * resid)[:, None])
    bread = np.linalg.inv(xtw @ X)
    correction = len(labels) / (len(labels) - 1) * (len(y) - 1) / dof
    cov = correction * bread @ (scores.T @ scores) @ bread
    return beta, np.sqrt(np.diag(cov)), ssr


def _child_keys(frame):
    return frame["study"].astype(str) + "::" + frame["subject_id"].astype(str)


def report_association_by_source(cells: pd.DataFrame) -> None:
    """The heterogeneity that motivated ``delta_psi``."""
    heading("Association by source")
    rows = []
    for study, group in cells.groupby("study"):
        scored = _log_or_and_weight(group)
        per_child = np.exp(scored["log_or"])
        non_vocal = group["sign_only"].sum() + group["both"].sum()
        rows.append({
            "source": study,
            "rows": len(group),
            "MH_odds_ratio": round(mantel_haenszel(group), 2),
            "reference_set": "within understood",
            "administration_OR_below_1": f"{(per_child < 1).mean():.0%}",
            "non_vocal_also_spoken": f"{group['both'].sum() / non_vocal:.1%}",
        })

    # nz_01: within-PRODUCED cells, so its "neither" spans all unproduced items.
    nz = cross_tab_sources.load_nz01_produced_cells()
    nz_cells = pd.DataFrame({
        "neither": nz["prod_signed_only"] * 0 + (675 - nz["prod_total"]),
        "sign_only": nz["prod_signed_only"],
        "speak_only": nz["prod_spoken_only"],
        "both": nz["prod_signed_spoken"],
    })
    nz_scored = _log_or_and_weight(nz_cells.assign(study="nz_01", age=nz["age"]))
    rows.append({
        "source": "nz_01",
        "rows": len(nz),
        "MH_odds_ratio": round(mantel_haenszel(nz_cells), 2),
        "reference_set": "all 675 items",
        "administration_OR_below_1": f"{(np.exp(nz_scored['log_or']) < 1).mean():.0%}",
        "non_vocal_also_spoken":
            f"{nz_cells['both'].sum() / (nz_cells['sign_only'] + nz_cells['both']).sum():.1%}",
    })
    dataframe_table(pd.DataFrame(rows), title="Sign-speech association by source",
                    show_index=False)

    # The reference set is not a detail: the same uk_07 data both ways.
    uk07 = cells[cells["study"] == "uk_07"]
    widened = uk07.assign(neither=674 - uk07["produced"])
    key_value_table("Why the reference set matters (uk_07, same rows)", [
        ("within understood", round(mantel_haenszel(uk07), 2)),
        ("over all 674 items", round(mantel_haenszel(widened), 2)),
    ])
    console.print(
        "[yellow]Both the magnitude and the direction of an odds ratio require "
        "the neither cell and a common reference set. The share of signed words "
        "also spoken does not need that cell, but remains a different descriptive quantity.[/yellow]"
    )


def report_age_confounding(cells: pd.DataFrame) -> None:
    """Compare age and study associations with uncertainty grouped by child."""
    heading("Age: gradient or confounding?")

    scored = _log_or_and_weight(cells)
    studies = sorted(scored["study"].unique())
    dummies = np.column_stack([(scored["study"] == s).astype(float) for s in studies])
    age_years = scored["age"].to_numpy() / 12.0
    y, w = scored["log_or"].to_numpy(), scored["weight"].to_numpy()

    key_value_table("Age distribution of psi-informing rows", [
        (s, f"median {g['age'].median():.0f} mo (IQR {g['age'].quantile(.25):.0f}"
            f"-{g['age'].quantile(.75):.0f}), n={len(g)}")
        for s, g in cells.groupby("study")
    ])

    # Age WITHOUT a study term is free to claim the between-study variation.
    beta, se, ssr_age = _wls(y, np.column_stack([np.ones(len(y)), age_years]), w, _child_keys(scored))
    _, _, ssr_study = _wls(y, dummies, w, _child_keys(scored))
    beta_adj, se_adj, ssr_both = _wls(y, np.column_stack([dummies, age_years]), w, _child_keys(scored))

    dataframe_table(pd.DataFrame([
        {"model": "age only (no study term)", "age_slope_per_year": round(beta[1], 3),
         "SE": round(se[1], 3), "z": round(beta[1] / se[1], 2),
         "weighted_SSR": round(ssr_age)},
        {"model": "study only", "age_slope_per_year": None, "SE": None, "z": None,
         "weighted_SSR": round(ssr_study)},
        {"model": "study + age", "age_slope_per_year": round(beta_adj[-1], 3),
         "SE": round(se_adj[-1], 3), "z": round(beta_adj[-1] / se_adj[-1], 2),
         "weighted_SSR": round(ssr_both)},
    ]), title="Age versus study as an explanation", show_index=False)
    console.print(
        "[yellow]Age alone looks strong, but fits worse than study alone. Adding age to "
        f"the study terms lowers the weighted SSR by {ssr_study - ssr_both:.1f}, from "
        f"{ssr_study:,.1f}. Study fixed effects absorb between-study age "
        "differences by construction, so the adjusted slope answers only the "
        "WITHIN-study question.[/yellow]"
    )

    # The direct test: hold age fixed and compare sources.
    for low, high in [(34, 56), (30, 60)]:
        window = cells[(cells["age"] >= low) & (cells["age"] < high)]
        dataframe_table(pd.DataFrame([
            {"source": s, "MH_psi": round(mantel_haenszel(g), 2), "rows": len(g),
             "median_age": round(g["age"].median())}
            for s, g in window.groupby("study")
        ]), title=f"Age-matched contrast, {low}-{high} months", show_index=False)


def report_level_gradient(cells: pd.DataFrame) -> None:
    """The level gradient, and the circularity that makes half of it unreadable."""
    heading("Developmental level")

    scored = _log_or_and_weight(cells)
    log_produced = np.log(scored["produced"].to_numpy() + 1.0)
    y, w = scored["log_or"].to_numpy(), scored["weight"].to_numpy()
    studies = sorted(scored["study"].unique())
    dummies = np.column_stack([(scored["study"] == s).astype(float) for s in studies])
    beta, se, _ = _wls(y, np.column_stack([dummies, log_produced]), w, _child_keys(scored))

    rows = [{"scope": "pooled (study-adjusted)", "slope": round(beta[-1], 3),
             "SE": round(se[-1], 3), "z": round(beta[-1] / se[-1], 2), "n": len(scored)}]
    for study in studies:
        g = scored[scored["study"] == study]
        b, s, _ = _wls(g["log_or"].to_numpy(),
                       np.column_stack([np.ones(len(g)), np.log(g["produced"] + 1.0)]),
                       g["weight"].to_numpy(), _child_keys(g))
        rows.append({"scope": study, "slope": round(b[1], 3), "SE": round(s[1], 3),
                     "z": round(b[1] / s[1], 2), "n": len(g)})
    dataframe_table(pd.DataFrame(rows),
                    title="Slope of log psi on log produced vocabulary",
                    show_index=False)
    console.print(
        "[yellow]CIRCULAR COVARIATE: produced = sign_only + speak_only + both, three "
        "of the four cells that define psi. Raising produced at fixed comprehension "
        "shrinks `neither`, but also changes the other cells. The odds ratio can "
        "rise or fall. Shared cells can induce association in either direction, "
        "so neither slope sign establishes a developmental effect.[/yellow]"
    )

    # es_01 is the only source carrying a developmental measure external to the
    # cells, so it is the only place the clean version of this test can be run.
    es_scored = {
        group: _log_or_and_weight(cross_tab_sources.within_understood_cells(
            "es_01", cross_tab_sources.load_es01_four_cell(group)[0]
        ))
        for group in ("DS", "TD")
    }
    rows = []
    for group, g in es_scored.items():
        for label, covariate in [("mental age (per 6 mo)",
                                  g["mental_age"].to_numpy() / 6.0),
                                 ("chronological age (per year)",
                                  g["age"].to_numpy() / 12.0)]:
            b, s, _ = _wls(g["log_or"].to_numpy(),
                           np.column_stack([np.ones(len(g)), covariate]),
                           g["weight"].to_numpy(), _child_keys(g))
            rows.append({"group": group, "covariate": label, "slope": round(b[1], 3),
                         "SE": round(s[1], 3), "z": round(b[1] / s[1], 2), "n": len(g)})
    dataframe_table(pd.DataFrame(rows),
                    title="es_01 against a covariate external to the cells",
                    show_index=False)
    key_value_table("es_01, identical instrument, both groups", [
        (group, round(mantel_haenszel(g), 2)) for group, g in es_scored.items()
    ])


def report_uk07_trial_arm(cells: pd.DataFrame) -> None:
    """Compare descriptive uk_07 association by recorded trial arm."""
    heading("uk_07 trial arm")
    source = cells[cells["study"] == "uk_07"]
    dataframe_table(pd.DataFrame([
        {"arm": arm, "timepoint": tp, "MH_psi": round(mantel_haenszel(g), 2), "n": len(g)}
        for (arm, tp), g in source.groupby(["group", "timepoint"])
    ]), title="Association by arm and timepoint", show_index=False)
    dataframe_table(pd.DataFrame([
        {"arm": arm, "MH_psi": round(mantel_haenszel(g), 2), "n": len(g)}
        for arm, g in source.groupby("group")
    ]), title="Association by arm (pooled over timepoints)", show_index=False)
    console.print(
        "[yellow]The control arm is higher pooled and at t1 and t2, but lower at t3. The "
        "t1 gap precedes any intervention, so it is a baseline imbalance between arms "
        "of 15 children. These rows cannot show whether the trial changed the "
        "association.[/yellow]"
    )


def main() -> None:
    cells = cross_tab_sources.load_within_understood_cells()
    report_association_by_source(cells)
    report_age_confounding(cells)
    report_level_gradient(cells)
    report_uk07_trial_arm(cells)
    heading("Conclusion")
    console.print(
        "The registered psi model has a study term and no age term. Read the "
        "updated slopes and child-cluster standard errors above. Failure to find "
        "an age association would not establish age invariance. See "
        "notes/202608121030-psi-heterogeneity-and-age-invariance.md."
    )


if __name__ == "__main__":
    main()
