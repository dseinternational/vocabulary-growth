# Review of fit handling, statistical comparisons and reports

> [!NOTE]
> Drafted with assistance from OpenAI Codex/GPT-6.

This review started from commit `278c1ee`. It covered the registered models, fit and comparison tools, report sources, runbooks and dated notes. The checks included rebuilding the prepared data, verifying the Edgin source, running the matched-pair analysis and fitting and rendering VG01 with development settings. Historical experiments received a code review. The review did not reproduce every archived estimate or run a reporting fit for every model.

## Findings that affect interpretation

- In the Down syndrome data, 64 children had later visits with no recorded comprehension count. Their empty sets of measurements previously contributed log scores of zero, the score for predicting an event with probability one. The comprehension comparison now counts only children with a measurement. Speech comparisons use their own observed outcomes.
- The five validation folds held 204, 193, 186, 183 and 177 children. The revised allocation distributes the same 943 children across folds of 189, 189, 189, 188 and 188 while retaining stratification. Models must use the same split when comparing predictions.
- In the Spanish study, the two children in each of the 186 matched pairs share a matching decision. Allowing for dependence within each pair changed the standard error of the group-only coefficient from 0.1701 to 0.1133. The fully adjusted standard error changed from 0.2391 to 0.2411. The fitted coefficients stayed the same. See the [correction to the matched-design analysis](202609031530-matched-design-decides-the-answer.md).
- An administration can supply only one of the two vocabulary measures. Monthly comprehension and speech tables now count observed administrations for each measure. Study-weighted curves also use the fitted age slopes in sensitivity analyses that allow those slopes to vary by study.
- The US study `us_03` supplies 284 of the 1,707 administrations in the current VG20 frame. The external prediction and profile commands now check study identity against each fitted model. They take an explicit study identifier when the CSV omits it. The [September review of the comparison criteria](202609090930-vg20-vg22-gate-status.md) records when the study entered the training data.
- External-study predictions now use the fitted sex effects and variation between children where the model includes them. Leave-one-out summaries use the same observed likelihood contributions whether calculated during fitting or later from a trace. A recovery comparison now evaluates the reference values and fitted curves at the same ages.

## Using the corrected outputs

Recompute the affected held-out comparisons before citing their scores or rankings. The new fold assignment requires new fold fits. Rebuild the external-study checks, leave-one-out summaries, recovery comparisons, sensitivity summaries and monthly report tables before using them in reports. A saved trace can support a new summary when it retains the required draws and passes the checks for that use. Follow the [full-refit runbook](../docs/runbooks/full-refit.md) when selecting fits for publication.

Fit validation now rejects an empty manifest. Resume uses the original model's engine. Trace compaction stages the trace and its manifest together before replacing the fit. The paper reads the current synced tables on each render, and the technical report shows the convergence caveats carried through sync. These changes were checked with temporary outputs. The review produced no new publication estimates.
