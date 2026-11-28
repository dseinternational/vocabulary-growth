# Critical review programme

> [!NOTE]
> Revised with assistance from OpenAI Codex/GPT-6 on 2026-09-17, 2026-10-07 and 2026-11-28.

Apply the reviews at the listed milestones. Record each finding and how it was resolved. See [milestone gates](#milestone-gates).

## Why this exists

The programme was agreed on 5 August 2026 after errors surfaced outside scheduled checks.

| What was wrong                                                     | How it was found                |
| ------------------------------------------------------------------ | ------------------------------- |
| Prose numbers had drifted from their fits                          | By chance, repeatedly           |
| A reported effect pointed in the wrong direction                   | Reading the output              |
| Prose mislabelled residual dispersion as between-child variation   | Challenging the wording         |
| A cross-population comparison used a model without subject effects | Reading the comparator's source |
| The cited disclosure appendix was empty                            | Following a cross-reference     |
| Two analysis recommendations failed scrutiny                       | Reviewing and testing them      |

Check recommendations from people and AI tools against evidence before acting on them.

## The reviews

### R1. Number provenance

**Checks:** every number in report prose comes from a current artefact at render time, a fixed constant such as the 810-item scale or a cited source. Flag hard-coded fit results.

**Produces:** a list of hard-coded fit-derived numbers with file, line, claimed value and current value.

**Fails if:** any prose number derived from a fit differs from the current artefact, or cannot be traced to one.

**Cadence:** after every refit, and before any draft freeze. Automate the source-value comparison where possible.

> Use the shared functions in `vocab_growth.report_cells` and each report's data helper to derive values and direction words from the same artefact. Label illustrative numbers as examples.

### R2. Claim and evidence

**Checks:** each substantive claim uses the right direction, quantity and population, and follows from the cited output.

**Produces:** claim-by-claim disposition (supported / overstated / unsupported / miscited).

**Fails if:** any claim is stated in a direction the posterior does not support, or attributes to a parameter a meaning it does not carry.

**Cadence:** before every draft freeze. Requires a reader who can challenge the interpretation.

### R3. Prior-to-posterior checks

**Checks:** every prior across every registered model, for prior CDF at the posterior mean and contraction (`1 − posterior sd / prior sd`). Flag parameters in either prior tail and those with contraction at or below zero. Non-positive contraction means the posterior standard deviation is at least as large as the prior standard deviation. It does not establish that the posterior equals the prior or that the data supplied no information. Examine changes in location and shape as well.

**Produces:** a table per model, with flags.

**Requires review if:** a reported quantity has non-positive contraction or a posterior mean outside the prior's central 90% interval. Record the explanation and any sensitivity analysis. A tail shift may reflect learning from the data; these flags are not automatic grounds for rejecting an estimate.

**Cadence:** after every refit. Mechanical.

### R4. Cross-reference and mechanism integrity

**Checks:** every `@sec-`/`@fig-`/`@tbl-` reference resolves; unused labels and figures are reviewed for relevance; every mechanism the report claims to have (an appendix, a disclosure path, a sensitivity analysis) exists and does what is claimed.

**Produces:** dangling references, orphaned labels, unreferenced figures, and claimed-but-absent mechanisms.

**Fails if:** the report describes a check, appendix or other mechanism that is missing or fails to do what the report claims.

**Cadence:** every render. Mechanical.

### R5. Data-rule audit

**Checks:** the exclusions and masks documented in prose match what the code applies, and the source files still contain what the provenance manifest says.

**Produces:** rule-by-rule agreement, with row counts.

**Fails if:** a documented exclusion is not applied, or an applied one is undocumented.

**Cadence:** on any data change. Mechanical.

### R6. Reproducibility spot-check

**Checks:** a model of record can be refitted using its recorded definition, data, code and environment. Compare diagnostics and substantive estimates, allowing for Monte Carlo variation.

**Produces:** the diagnostic comparison.

**Cadence:** once before release, on the headline models.

### R7. Adversarial statistical review

**Checks:** an independent reader, briefed to _break_ the conclusions rather than confirm them, tests whether the target quantities are identified, how conclusions depend on priors, which population they describe, and whether a simpler explanation fits.

**Produces:** written challenges with responses recorded, including challenges that were accepted.

**Cadence:** once before release. Human and external. The 2026-07 review (#157) is the model.

### R8. Plain-language and overclaiming review

**Checks:** whether a parent, teacher or other non-specialist reader would take away something the models do not support, especially around individual prediction, and whether uncertainty survives the translation into plain language.

**Produces:** passages that mislead, with suggested rewording.

**Cadence:** before release, on the summary and findings chapters. Human, and not the author.

### R9. Representativeness and ethics

**Checks:** whether the sample's limits are stated where a reader will meet the numbers, not only in a methods chapter. The studies are not a random sample of children with Down syndrome. Check that descriptions of individual expectations do not imply population norms.

**Produces:** passages that overstate representativeness or imply population norms, with proposed revisions.

**Cadence:** before release. Human, ideally including someone outside the project.

## Milestone gates

| Milestone             | Must pass                                                 |
| --------------------- | --------------------------------------------------------- |
| After any refit       | R1, R3, R4                                                |
| After any data change | R5; refit affected models if their prepared frames change |
| Before a draft freeze | R1, R2, R4                                                |
| Before release        | all of R1–R9                                              |

A failed review blocks the unsupported claim. Disclosure can explain a limitation, but it does not make every result suitable for publication or override the fit-validation requirements. Revise, qualify or remove the claim according to the finding.

## Automation

Use checked-in tools where they cover the question. `scripts/prior_vs_posterior.py` writes the prior comparison, while the fit and comparison validators check recorded provenance. The test suite checks the model inventory, notes index and runbook model lists. These checks do not establish that every claim, link or interpretation is sound. Review rendered pages and record the remaining checks explicitly.
