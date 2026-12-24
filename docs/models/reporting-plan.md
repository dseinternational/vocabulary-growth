# Reporting plan for the vocabulary study

> [!NOTE]
> Drafted with assistance from OpenAI Codex/GPT-6. Revised with assistance from Claude Code/Opus 5.6 on 22 and 23 December 2026.

The study owner's decision of 12 December 2026 is to organise the paper by research question. Seven models supply estimates. Two further models require full validation while their roles are undecided. The [decisions of 22 December](#decisions-of-22-december-2026) settle how the paper uses the refit. We keep the definitions and history of all 23 registered models so that readers can reconstruct the analysis. The [inventory](README.md#model-roles) and [catalogue](../../src/vocab_growth/models/catalogue.py) retain their existing roles. A role identifies the intended source of an estimate. Each fit still needs to pass the [publication checks](../runbooks/full-refit.md#3-render-and-compare).

## Which model answers each question?

| Question                                                                               | Source                                     | Interpretation                                                                                                                                                                                          |
| -------------------------------------------------------------------------------------- | ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| How many words do children with Down syndrome understand and say at different ages?    | VG20                                       | Report reference trajectories separately from distributions of possible counts for a new child. Distinguish the age when a curve crosses a milestone from the distribution of children's crossing ages. |
| How do children differ in comprehension and in the share of understood words they say? | VG20                                       | The association concerns persistent differences between children. It cannot show how a change in one child's comprehension affects later speech.                                                        |
| How many words do children sign, and how much does signing add to speech?              | VG15                                       | Estimate overlap within understood words and count a word spoken and signed only once in total expressive vocabulary.                                                                                   |
| Do children who sign a larger share also say a larger share?                           | VG24                                       | Report the correlation between children's signed and spoken shares separately from overlap on individual words.                                                                                         |
| How do the age trajectories compare with typical development?                          | VG11 for speech and VG12 for comprehension | Compare on common support for each outcome. Lead with matched age when comparing total spread.                                                                                                          |
| How does speech compare at matched comprehension?                                      | VG20 and VG21                              | Use the joint reference at 8–22 months. State which comprehension levels both samples support. Limit the headline to 100–200 words understood.                                                          |
| How does the association between comprehension and spoken share compare across groups? | VG20 and VG23                              | The typically developing reference covers 8–18 months. State the window, the possible contribution of shared reporting and VG23's bias. Claim only the direction.                                       |

## Where to report the evidence

- **Paper and plain-language summary.** Lead with vocabulary counts, variation and comparisons. In the paper, describe the exploratory workflow, decisions informed by these data, checks that affect the conclusions and remaining uncertainty. Draw the summary and prediction materials from the same reviewed results.
- **Technical supplement.** Submit the technical report PDF with the paper. Give the specifications, priors, data support, diagnostics, predictive checks, recovery and sensitivities for the reported quantities. Use a short [model development and selection section](../report/methods-models.qmd#sec-model-family) to show what prompted each consequential change, what was tried, what the evidence allowed and what remains uncertain. Include unsuccessful alternatives that limit a claim.
- **Public reports.** Refresh the seven reporting pages and the substantive comparison book after approval. Include a comparator page only when a reported conclusion needs its evidence. Keep the technical book and traces out of public uploads.
- **Repository and archive.** Keep the full inventory, report templates, definitions, dated decisions and reproducible commands. Preserve previous outputs with their fit tags in the internal archive. Cite historical evidence with its date and limitations. Regenerate any numerical comparison used as current evidence on compatible fits.

## When to revisit earlier models

| Models                     | Use in this study                                                                                                     | Reason to refit                                                                                                                                                                                                                                                                        |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| VG01–VG05, VG07–VG09, VG14 | Historical development only. Retire their routine fits, recovery, sensitivity runs and refreshed reports.             | A specific replication question requires the original structure. Illustrations simulated from priors need no posterior fit.                                                                                                                                                            |
| VG10                       | Comparator for the independence assumption and data or prior checks currently implemented only there.                 | A retained check needs it. Prefer testing the assumption directly on VG20 when possible. Account for the difference in sex adjustment.                                                                                                                                                 |
| VG13                       | Historical 8–18-month joint reference, superseded for matched comprehension.                                          | A specific question about the narrower window requires it. VG23 also differs in sex adjustment.                                                                                                                                                                                        |
| VG19                       | Comparator allowing child rates to vary.                                                                              | Reassess the [72-month comprehension limit](../../notes/202609091700-comprehension-cap-check-rerun.md) with VG20 and, for the original control, VG10.                                                                                                                                  |
| VG22                       | Alternative linking child levels and rates across outcomes.                                                           | Reopen the [decision to retain VG20](../../notes/202609091200-vg20-vg22-gate-resolved.md) after new follow-up or a justified change to the model. Preserve the limits on rate estimates and the [statistical corrections](../../notes/202609231200-statistical-review-corrections.md). |
| VG16                       | Separate exploratory question about earlier comprehension and later speech. Its numerical estimate remains withdrawn. | A separate investigation requires the corrected lag, sensitivities, recovery and forward validation. These are outside the submission plan.                                                                                                                                            |

Record the question and required fits before starting a comparison. Use common observations and the same validation splits when comparing predictive scores. The [December review](../../notes/202612081100-repository-review.md) identifies results that require regeneration, including new fits for changed folds. Retain evidence of failed checks. An omitted or inconclusive check cannot support a claim of robustness.

## Decisions of 22 December 2026

The study owner made these six decisions after the [`fits/2026-12-12` refit](../../notes/202612131500-refit-campaign-fits-2026-12-12.md). The seven sources above stay the same. The figures come from that record and from the [comparison book](../../notes/202612131500-refit-campaign-fits-2026-12-12.md#publication) published on 17 December. DS means Down syndrome and TD means typically developing. Square brackets show 89% intervals.

### 1. Lead with matched age when comparing total spread

Total spread is the standard deviation, in words, of one assessment of a new child. At 18 months it is 67 words understood for DS children and 115 for TD children. This comparison includes the groups' difference in expected vocabulary at the same age.

Recovery tests found that VG12 understates TD spread in words understood by 4–10% at 15–30 months ([#431](https://github.com/dseinternational/vocabulary-growth/issues/431)). From 15 months the true difference is therefore probably larger than the reported one. VG11 overstates TD spread in words spoken at 9–18 months by 1.5–16%, which is less than two words. Item 4.1 of the [publication checklist](https://github.com/dseinternational/vocabulary-growth/issues/415) requires both biases to be stated with the results.

Put the comparison at matched vocabulary level in the supplement, with the bias stated. There DS children vary more in words understood: the TD spread is 0.83–0.88 times the DS spread, and a rough correction for the bias at 200–300 words moves the ratio nearer 0.90. For words spoken the direction depends on the level. DS spread is larger at 10–100 words and TD spread is larger at 300.

### 2. Limit the matched-comprehension headline to 100–200 words understood

Show both estimates of the share of understood words that children say. They agree that the TD share is higher at 100–200 words, but not at 50 or 300 words.

| Words understood | Reference curves, TD | Reference curves, DS | Study-weighted, TD | Study-weighted, DS |
| ---------------: | -------------------: | -------------------: | -----------------: | -----------------: |
|               50 |                 0.05 |                 0.03 |               0.05 |               0.05 |
|              100 |                 0.09 |                 0.04 |               0.10 |               0.07 |
|              150 |                 0.15 |                 0.06 |               0.16 |               0.09 |
|              200 |                 0.22 |                 0.13 |               0.24 |               0.14 |
|              300 |                 0.43 |                 0.42 |               0.50 |               0.38 |

Both estimates compare populations. Neither shows a difference between individual children matched on comprehension.

### 3. Review and record the sampling warnings now

The review covers VG11, VG12, VG21, VG23 and VG26 (checklist item 5.1). All five pass the R-hat and effective sample size checks. VG11 and VG21 each had 12 divergent transitions in 36,000 draws and VG12 had three. The energy diagnostic, BFMI, was low in every model except VG11, at 0.20–0.26.

The study owner accepted these warnings for publication on 17 December, but the review itself is still to be done. The source of the comparison book has said so since 23 December. The copy published on 17 December says that the warnings for VG11, VG12 and VG21 were "reviewed and accepted", and that stays wrong until the book is published again.

### 4. Keep VG25 and VG26 out of the paper

Both models stay unclassified. VG25's association between earlier signing and later speech is 0.44 [0.27, 0.62] on the log-odds scale, but it fell to 0.14–0.25 in four of ten sensitivity fits. Using VG26 instead of VG21 changes the matched-comprehension shares by at most 0.002. VG26 also overstates the TD correlation between comprehension and spoken share, as VG23 does. Their roles remain open in [#297](https://github.com/dseinternational/vocabulary-growth/issues/297) for VG25 and [#240](https://github.com/dseinternational/vocabulary-growth/issues/240) for VG26.

### 5. Submit without the outstanding checks

The paper does not wait for these checks. Report each one as a limitation where it affects a claim, and otherwise as later work.

- **Held-out validation of the TD references**, deferred on 16 December ([#240](https://github.com/dseinternational/vocabulary-growth/issues/240)). The paper makes no held-out predictive claim about them.
- **A converged Gompertz comparison** ([#330](https://github.com/dseinternational/vocabulary-growth/issues/330)). The [existing result](../../notes/202612171430-gompertz-mean-test-results.md) is indicative only and gives no reason to change a mean function.
- **VG11's three failed sensitivity fits.** One of them, `no-study-threshold`, bears on the age comparison for speech. The same change lowered words spoken by 6–11% in the joint TD models, so state this as a limitation of the TD speech curve.
- **The `a1-tau-age-varying` fits for VG12 and VG21**, which cannot pass the current convergence check ([#434](https://github.com/dseinternational/vocabulary-growth/issues/434)).

### 6. Report the TD correlation with its bias and claim only the direction

Report VG23's estimate of the correlation between children's comprehension and the share of understood words they say, and state its bias beside it. The estimate is 0.12 [0.09, 0.16] for TD children. VG20's estimate for DS children is 0.44 [0.37, 0.52]. Claim only that the correlation is higher in DS children, and do not interpret the size of the difference.

In three recovery tests VG23 overstated the correlation by 0.03–0.05, and two of the three 89% intervals excluded the true value. VG20 recovered it without bias. The true TD correlation is therefore probably lower than reported, which would widen the difference and leave its direction unchanged. VG23's interval is probably too high and too narrow. The cause is unknown, and using VG26 would not remove the bias ([#433](https://github.com/dseinternational/vocabulary-growth/issues/433)).

## Decisions after validation

Keep VG25 and VG26 unclassified and subject to full publication checks under [the recorded decision](https://github.com/dseinternational/vocabulary-growth/issues/415#issuecomment-7461846236). The [publication checklist](https://github.com/dseinternational/vocabulary-growth/issues/415) tracks the refit and review. Validation alone confers no reporting role.

- **VG24 and VG15.** Before transferring any further quantity to VG24, compare signed trajectories, word-level overlap and total expressive vocabulary on compatible fits. Check predictive performance, sensitivity to assumptions and recovery of the correlated child effects, including the independent case. Retain VG15 wherever the evidence is insufficient.
- **VG26 and the two joint references.** Assess the [VG26 proposal](https://github.com/dseinternational/vocabulary-growth/issues/240#issuecomment-5590216311) and [additional check](https://github.com/dseinternational/vocabulary-growth/issues/240#issuecomment-5591474978). Compare VG26 with VG21 on the same window and held-out children and studies. Check calibration, recovery, sensitivity to checklist ceilings and whether the association is stable relative to VG23's shorter window. Changing the window changes the population described. Decide each role separately.
- **VG25.** Run the [adoption checks](https://github.com/dseinternational/vocabulary-growth/issues/297), including forward validation. Reserve the prospective signing association for separate consideration. It supplies no estimate for this paper.

If both consolidations are justified, five models could cover these questions. Until the study owner records a change, use the seven sources above. A change requires the inventory, catalogue, affected reports and comparison inputs to agree, followed by [fit and comparison validation](../runbooks/full-refit.md#which-models-a-run-covers).
