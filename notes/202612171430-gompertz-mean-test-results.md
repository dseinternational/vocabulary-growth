# Gompertz mean function at `test`: results from `fits/2026-12-12`

> [!NOTE]
> Drafted with assistance from Claude Code/Opus 5.5.

**Date:** 2026-12-17. **Question:** issue [#330](https://github.com/dseinternational/vocabulary-growth/issues/330) asks whether a Gompertz mean function predicts our data as well as the logit-linear trend plus HSGP mean, with everything else held fixed. [The harness note](202610011200-gompertz-mean-harness.md) built the comparison and queued its `test`-tier runs. This note records those runs against the harness note's §6 prediction and §7 done-when. **Runs:** stage D of the [`fits/2026-12-12` campaign](202612131500-refit-campaign-fits-2026-12-12.md), on 16 December 2026 from 16:49 to 19:01 UTC, one step at a time, at tag `fits/2026-12-12` (`54667b7`). **Output:** `experiments/gompertz-mean/` in the campaign's output root, archived in `dsestdsresswc/outputs/vocabulary-growth/54667b7/output/experiments/gompertz-mean/`.

**In short:** no comparison favours the Gompertz mean. The paired PSIS differences favour the HSGP baseline in five of six comparisons and tie in the sixth, but PSIS is unusable on all six. The leave-one-subject-out run also favours the baseline, but 9 of its 10 fold fits missed the gate. Only one of the seven fits passed the convergence gate, and the Gompertz arms of VG12 and VG20 fail on their own parameters. By the harness note's rule, those arms have not answered the question, so #330's done-when is not met. The result is indicative only. It gives no reason to change any mean function.

## 1. Convergence

All fits used `test`: 4 chains of 2,000 draws after 2,000 tuning steps. The harness reports a missed gate as REVIEW and continues.

| Fit                        | Divergences | Max R-hat | Min bulk ESS | Parameters that failed R-hat or ESS                                               |
| -------------------------- | ----------: | --------: | -----------: | --------------------------------------------------------------------------------- |
| VG20 baseline              |           0 |    1.0194 |          393 | `eta_u` and `g_unit_u_hsgp_coeffs[2]` to `[5]`                                    |
| VG20 Gompertz (ratio too)  |           0 |    1.0109 |          362 | `T_i_u`, `A_share_u`                                                              |
| VG20 Gompertz (`flexible`) |           0 |    1.0219 |          341 | `k_g_u`, `T_i_u`, `A_share_u`, and three `delta` offsets                          |
| VG12 baseline              |          52 |    1.0109 |          470 | `tau_subject`; energy BFMI 0.194                                                  |
| VG12 Gompertz              |           0 |    1.0176 |          196 | `k_g`, `T_i`, `A_share`, the variance partition and the concentration; BFMI 0.193 |
| VG11 baseline              |          19 |    1.0166 |          284 | `eta`, `g_unit_hsgp_coeffs[6]` and `[7]`                                          |
| VG11 Gompertz              |           0 |    1.0046 |          791 | None: passed                                                                      |

The baselines miss on the parameters that their models of record also find hardest, the GP amplitude and coefficients and VG12's child scale, and they do so with under a quarter of the `rep` draws. The Gompertz arms of VG20 and VG12 miss on the Gompertz's own `k_g`, `T_i` and `A_share`, the ridge the harness note's §4 expected when the asymptote is weakly observed. The harness note's §5 says that such an arm has not answered the question, and that the remedy is a reparameterisation, not more draws.

## 2. Paired PSIS-LOO, Gompertz minus baseline

Same rows in both arms. A spoken row with zero observed comprehension has a constant log-likelihood and is dropped from both: 12 of VG20's spoken rows.

| Curve              | Gompertz arm        |   Rows | ELPD diff (SE) | Rows with Pareto k above 0.7, baseline / Gompertz |
| ------------------ | ------------------- | -----: | -------------- | ------------------------------------------------- |
| VG12 TD understood | Gompertz            |  7,049 | −51.5 (12.4)   | 34% / 34%                                         |
| VG11 TD spoken     | Gompertz            | 18,500 | −800.2 (40.6)  | 42% / 41%                                         |
| VG20 DS understood | ratio also Gompertz |  1,300 | −22.1 (5.0)    | 24% / 22%                                         |
| VG20 DS spoken     | ratio also Gompertz |  1,408 | −57.0 (12.7)   | 24% / 22%                                         |
| VG20 DS understood | `flexible`          |  1,300 | −26.8 (4.8)    | 24% / 24%                                         |
| VG20 DS spoken     | `flexible`          |  1,408 | +2.5 (5.7)     | 24% / 24%                                         |

As the harness note's §4 found at `dev`, PSIS-LOO is unusable on every comparison: 22–42% of rows exceed the threshold. These differences are reported with their diagnostics and are not predictive scores. With `flexible`, VG20's spoken ratio keeps its flexible mean, so the spoken comparison isolates the comprehension mean's effect on speech; it is a tie.

## 3. Leave-one-subject-out, VG20

Five stratified subject folds of VG20's frame (943 children), comparing the baseline with the arm whose ratio is also Gompertz. Gompertz minus baseline, with the paired standard error:

| Outcome    | Children | ELPD diff (paired SE) | Difference ÷ SE |
| ---------- | -------: | --------------------- | --------------: |
| Both       |      943 | −39.6 (13.7)          |            −2.9 |
| Understood |      806 | −7.8 (3.9)            |            −2.0 |
| Spoken     |      763 | −28.3 (12.2)          |            −2.3 |

Only 1 of the 10 fold fits passed the gate: the Gompertz arm's fold 0. The baseline folds missed on the GP amplitude and coefficients, with max R-hat 1.0098 to 1.0166; fold 2 missed on ESS only. The other four Gompertz folds missed with max R-hat 1.0115 to 1.0152, on `k_g_u`, `T_i_u` and `T_i_q` among others. None had more than one divergence. The `flexible` arm's LOSO run was not scheduled; at this run's measured cost, 30 minutes for 10 fold fits, it would take about 30 minutes more. The harness note recommends it when the default arm loses on speech, as it does here.

## 4. Against the prediction

The harness note's §6 recorded this prediction in advance:

| Prediction                                        | Result                                                                                                                                                                                       |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| TD production (VG11) indistinguishable            | Not tested. PSIS favours the baseline by 800 (SE 41), but PSIS is unusable here (42% of rows) and the baseline missed the gate.                                                              |
| DS curves (VG20) favour the flexible mean         | Consistent. PSIS favours the baseline on both outcomes, except a tie on speech with `flexible`. LOSO favours it by 2.9 standard errors. But both Gompertz arms fail on their own parameters. |
| TD comprehension (VG12) favours the flexible mean | Consistent in direction: −51.5 (SE 12.4). Not a test: PSIS is unusable (34% of rows) and the Gompertz arm fails on its own parameters.                                                       |

## 5. Conclusion

- **No mean function should change.** In no comparison does the Gompertz mean score better than the HSGP mean by more than its standard error. VG20's LOSO, which does not depend on PSIS, favours the HSGP mean, but 9 of its 10 fold fits missed the gate.
- **#330's done-when is not met.** It needs converged `test` fits of both arms of all four curves; one of seven fits converged. The Gompertz arms of VG12 and VG20 fail on `k_g`, `T_i` and `A_share`, so by the harness note's own rule they have not answered the question.
- **What a formal answer would take.** Reparameterise the Gompertz arm as the harness note's §5 proposes: sample the curve's values at two ages and derive `k_g` and `T_i` from them. Then rerun the seven fits and the LOSO, which took 2 h 10 min at `test` on the campaign VM against the harness note's workstation estimate of 6.5 hours. A TD answer also needs refit-per-fold scoring of the Gompertz arms, which this harness does not provide. Whether the indicative result suffices to close #330 is for the study owner.
