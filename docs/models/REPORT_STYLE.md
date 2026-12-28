# Model report house style

> [!NOTE]
> Revised with assistance from OpenAI Codex/GPT-6 on 2026-09-17, 2026-10-07 and 2026-12-08, and from Claude Code/Opus 5.6 on 2026-12-23.

Each `docs/models/vgNN/index.qmd` is copied into a fit's output directory and rendered there. Each page reports one fit. Open with the question, the outcomes and the few assumptions that distinguish this model. Keep the explanation to a few sentences.

Keep prose beside the result it helps interpret. A reader needs to know whose count an interval describes, which observations inform an estimate and what a check can reveal. Leave derivations, model history, decisions about the paper and earlier runs in the [model inventory](README.md), [prior guide](PRIORS.md), [reporting plan](reporting-plan.md) or [dated notes](../../notes/README.md). Use absolute repository links from standalone reports.

## Keep measurements in their source files

Read prior settings, fitted quantities, sample sizes and diagnostics at render time. Do not copy them into template prose. Use the shared report cells or display the exported table beside the explanation.

Generate statements about the direction or size of an association from the fit. Keep warnings, failed checks and gaps in the evidence visible. Put secondary material such as individual parameter prior plots, full tables and smoothed copies of figures behind descriptive, expandable summaries.

## Shared report cells

The functions in `vocab_growth.report_cells` read the fit's manifest and exported tables. Use `echo: false` and `output: asis` for cells that print Markdown.

| Purpose                                   | Functions                                                                                                                     |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| Sampling, model and reading route         | `render_sampling_banner`, `render_model_at_a_glance`, `render_reading_routes`                                                 |
| Prior settings and learning from the data | `render_priors_table`, `render_prior_posterior_contraction`                                                                   |
| Data included in the fit                  | `render_frame_composition`                                                                                                    |
| Diagnostics                               | `render_diagnostic_verdict`                                                                                                   |
| Estimates and variation                   | `render_headline_quantities`, `render_variation_table`, `render_expectations_table`, `render_sex_section`                     |
| Interpretation                            | `render_family_notes`, `render_dispersion_scope`, `render_conditional_production_check`, `render_reference_child_calibration` |
| Out-of-sample assessment                  | `render_loo_section`                                                                                                          |
| Named parameters                          | `render_parameter_rows`, `interval_side`, `render_child_correlation`                                                          |
| Sensitivity and recovery comparisons      | `render_robustness_matrix`, `render_recovery_matrix`                                                                          |
| Glossary                                  | `render_model_glossary`                                                                                                       |

The comparison functions also print the explanation of their verdicts, so a page adds only what is specific to its own variants. Every model whose role requires publication validation shows both. `MODEL_TERMS` in `vocab_growth.glossary` lists the terms each page defines.

Other shared helpers supply convergence caveats and predictive calibration. Follow an existing model template for their imports. Check function signatures in the source before adding a call.

Some report cells read files generated after sampling. `scripts/prior_vs_posterior.py --table --model <key>` writes the prior-to-posterior comparison, and `scripts/emit_factor_correlation.py` writes VG22's implied correlation matrix. Generate these before `--render-only`. A missing-file message is a request for an artefact, not evidence that the check passed.

The reporting pipeline copies shared `_*.qmd` includes beside the rendered template. Use `_data.qmd`, `_diagnostics.qmd` and `_predictive_assessment.qmd` for the common checks. The univariate, bivariate and signing reports also share sections where their engines supply the same outputs. Keep model-specific estimates and any calls to the sensitivity and recovery matrices in the individual template.

## Report order

1. AI attribution, sampling banner, brief model description, fit summary and reading routes. Make the diagram and glossary available here.
2. Prior settings, any dependence on the sample and prior predictive checks.
3. Data composition and the observations supporting model-specific estimates.
4. Convergence verdict and warnings, parameter diagnostics, sampler plots and prior-to-posterior comparison.
5. Findings, expected trajectories and distributions of possible counts where available.
6. Posterior predictive checks, monthly estimates and any estimates by sex.
7. Predictive calibration and out-of-sample assessment, then sensitivity and recovery evidence where available.
8. Limits on interpretation and use.

Keep the section IDs tested in `tests/test_report_template_pages.py`, including `sec-ppc` for the posterior predictive checks. Put a navigation anchor on a plain wrapping div when a callout cannot carry it.

## Explain the quantity being shown

Write for a reader who understands basic arithmetic but may not know statistical terminology. Define a term before relying on it. Use a descriptive caption and explain how each figure answers the model's question. State the interval convention; the default outer and inner intervals contain 89% and 50% of posterior draws, with equal probability in their two tails.

Distinguish these targets wherever they appear:

- A reference curve sets study and child effects to zero. It need not equal the average or median of the sampled children.
- A new child's expected trajectory includes uncertainty about persistent child effects. The `p_subject_marginal_*` and `Ey_subject_marginal_*` summaries describe draws of that new child's proportion and expected count. They are not intervals on a population average.
- An estimate averaged over children integrates their effects before it is summarised. Name that target explicitly and check how the source calculation averages it.
- A future observed count also includes variation between assessments. Use this distribution for statements about a child's possible observed score.

For models with sex as a covariate, the reference curve uses the midpoint on the logit scale. It is not generally the arithmetic average of girls' and boys' expected counts.

Explain concentration, $\kappa$, as residual variation at a given expected count. Larger values mean less count variation. Its level depends on the outcome, denominator and other variation already represented in the model. Comparing two concentration curves alone does not establish a difference in total variation between children.

A curve of production ratio against comprehension can trace the reference child's path through age. It does not, by itself, estimate the spoken share among all children who understand a given number of words. Retain age markers and observed comparisons, and name the target in the caption.

## Explain what predictive scores assess

Match the LOO description to the likelihood term held out. For a multi-outcome model, holding out a spoken likelihood term while retaining observed comprehension is a conditional assessment. It is not a forecast of every outcome for a new child. Aggregating terms by administration does not by itself remove outcome information used in denominators or lag predictors.

VG15's per-outcome scores exclude the counts of words in each speech and signing category that inform $\psi$. Its combined administration score includes those counts when the fit supplies the composition likelihoods. That score assesses prediction of the joint observations. It cannot isolate the accuracy of $\psi$. VG16 and VG25 report a single conditional spoken score because an earlier count can enter a later row's lag predictor. Use the dedicated child-held-out or forward-scoring procedures for the questions they were designed to answer.

See the [model inventory](README.md), [prior guide](PRIORS.md) and [critical-review programme](../runbooks/critical-review.md) for model roles, assumptions and release checks.
