# Review of code, reports and notes, December 2026

> [!NOTE]
> Drafted by an LLM-based AI tool (Claude Code/Opus 5.6).

This review started from commit `667c817`. It covered the package, scripts, experiments, tests, report sources, runbooks, notes and continuous integration. It found no error in a likelihood, prior or prepared data frame, and it changes none of them. No model needs refitting because of this review. The December fits of record still validate only from their tag, `fits/2026-12-12`, because the package code has changed since.

No reporting trace was available during the review. The changes below are established from the code, the prepared data and tests, but their effect on published figures has not been measured.

## Outputs that change when they are next generated

- **Study-weighted curves and study fans.** One set of study weights, taken from every administration, served both outcomes. A study that never recorded an outcome still contributed to that outcome's curve. In the VG20 data, `us_03` has no spoken count but took up to 39% of the weight in the spoken curve, and `nz_01` has no understood count but took up to 24% in the understood curve. Each outcome now uses only the administrations that recorded it. This also changes the weighted Down syndrome and typically developing comparisons, including those at matched comprehension.
- **Total spread at a matched vocabulary level.** These tables covered ages beyond each outcome's reporting limit. They now stop where the attainment delay beside them stops, so some levels disappear.
- **Observation counts in the signing models' monthly tables.** The counts left out the 434 administrations that enter the model as cross-tabulations. For VG15 the spoken count is 1,420, not 986, and the signed count is 684, not 250. The estimates do not change.
- **Robustness matrices.** A variant could be reported as failed because another variant with a similar name had failed. Rows kept from an earlier baseline were not marked as stale if they had converged with caveats. Verdicts of rows compared with the current baseline do not change.
- **Monthly count figures.** Words understood, spoken and signed now have their own colours.

## Corrections to published text

- Recovery tests of the December fits found bias in VG11, VG12, VG21, VG23 and VG26. The study owner decided on 22 December to report it with the estimates. Each model page now states its own bias. The comparison book and the supplement state those that affect their results.
- The supplement described the wrong prior for the spread between children in VG11 and VG12.
- The supplement gave 218 participants for `uk_01`. The data file holds 219 administrations from 130 children. The original project report gives 218. The study owner confirmed the new wording on 2026-12-23.
- The intervals in the [sex-differences note](202609041206-sex-differences-in-vocabulary.md) treated repeated visits by one child as independent. With standard errors clustered by child, the Down syndrome interval for the ratio of words spoken to words understood includes zero.
- The anchoring illustration levelled off words understood above 84 months, which the model does not do.

Published pages keep the old text until they are rendered and uploaded again.

## Fit handling and publication

- Uploaded reports and fit manifests could contain local file paths, which can include a username. New ones do not. Manifests written before this review still do, and copies already uploaded were not inspected.
- A `rep-lite` fit can no longer replace a `rep` fit of record.
- The executable signature now records `arviz-stats`, which supplies the leave-one-out and convergence calculations. A fit made before this change cannot be resumed with `--allow-implementation-change`, because that option requires the same numerical libraries.
- An engine now refuses a definition option that it would have ignored. No registered model or variant sets one.
- The VM campaign's reporting stage could not finish, because its `us_03` profile step had no study identifier. The step now has one, and the stage also renders the VG23 and VG25 pages again after their comparisons. The campaign has not been run since these changes.

## Left for a decision

- VG11's `tau-wide` and `tau-narrow` variants change only the study scale. Its variance partition sets the child scale, so no variant tests that scale with a wider or narrower prior.
- The [partition calibration script](../scripts/experiments/calibrate_partition.py) does not reproduce VG12's registered prior. At the registered reference proportion of 0.1041 it returns a total variance of `LogNormal(-0.11, 0.60)` and a share of `Beta(0.78, 1.01)`. The registered values are `LogNormal(0, 0.8)` and `Beta(3.9, 2.1)`. No prior was changed.
