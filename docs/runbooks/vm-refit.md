# Refit campaigns on a dedicated VM

> [!NOTE]
> Drafted with assistance from Claude Code/Opus 5.5; revised with OpenAI Codex/GPT-6. It carries forward the lessons of the 2026-07 and 2026-08 VM runs, recorded in the full-refit runbook before 2026-09-15.

<!-- cspell:words Noto -->

The study owner decided on 2026-10-01 that full refits are scheduled on a separate VM, so the project workstation stays free for development. Use the actual launch date for the cycle's `fits/YYYY-MM-DD` tag. The dates in the commands below are examples. A campaign runs from a clone pinned at that tag, which is the [pinned-worktree procedure](full-refit.md#5-running-a-cycle-from-a-pinned-worktree) with a whole machine in place of a worktree. Everything in the [full-refit runbook](full-refit.md) about convergence, escalation and publication still applies; this page covers the machine and the campaign scripts.

## What a campaign runs

The [reporting plan](../models/reporting-plan.md) adopted on 12 December 2026 replaces the earlier plan to regenerate every model report. The [publication checklist](https://github.com/dseinternational/vocabulary-growth/issues/415) tracks the work before launch. Use the following scope when preparing the next campaign.

| Stage | Planned work                                                                                                                                                                           | What to check                                                                                                                                                   |
| ----- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A     | Fit VG15, VG20, VG24 and VG25 in the DS pool, then VG11, VG12, VG21, VG23 and VG26 serially.                                                                                           | All nine need full validation. VG25 and VG26 remain candidates.                                                                                                 |
| B     | Fit VG10 for the [named data and prior checks](full-refit.md#required-data-handling-sensitivities) while these depend on it. Add any further comparator only for a recorded question.  | No routine development batch. A decision to repeat the age-limit check adds VG19. A decision to reopen the rate comparison requires VG22 and its rank variants. |
| C     | Fit the reporting models' data and fallback variants, selected VG10 checks and VG25 arms. Run the VG25 forward score and recovery for VG15, VG20, VG24, VG25, VG11 and VG12.           | Keep the independent VG24 cell, the three VG25 cells and VG12's `free-scales` check. Defer VG14 and the separate VG16 programme.                                |
| D     | Run the remaining sensitivities for the nine, recovery for VG21, VG23 and VG26, the Gompertz comparison and TD held-out checks by child and study.                                     | Use common folds for VG21 and VG26. Do not schedule recovery solely because a historical model has never had it.                                                |
| P     | Prepare substantive comparisons, the in-sample `us_03` comprehension profile for VG20, robustness matrices for the selected arms, updated pages, figure sync and the technical report. | Validate all contributors. Review caveats and placeholders. Nothing is uploaded.                                                                                |

### Before using the reduced plan

**The current `campaign.sh` still plans the full registry.** Omitting stage B alone leaves later stages requesting omitted fits. The [7 December tag](https://github.com/dseinternational/vocabulary-growth/issues/415#issuecomment-7486763181) predates this decision and the [comparison corrections](../../notes/202612081100-repository-review.md). Preserve it as a historical record. Use a fresh tag and output root for the revised campaign once the following changes are implemented and checked.

1. Align the stage lists, the replication driver's comparison phase and `tests/test_vm_campaign.py` with the selected fits. Keep coverage of every publication model, registered names, variant prerequisites, designed recovery cells and serial TD fitting. Check that every scheduled comparison and page has its inputs.
2. Keep `loo_compare.py` (VG05 and VG07), `loso_compare.py` (VG07–VG09) and `compare_models.py` (also VG09 and VG10) for deliberate historical comparisons. The comparison book uses `compare_ds_td_re.py comprehension` for matched comprehension. Preserve the current per-fit diagnostics and held-out checks. Check that DS panels generated from VG20 identify it correctly.
3. Restrict `predict_new_study_checks.py` to `--models vg20` for the planned `us_03` profile, keeping the original age bands and in-sample label. Compare only selected sensitivity arms against the corresponding baseline. Re-render pages that read those results after the tables exist.
4. Dry-run the plan and inspect the individual commands before provisioning. Check that it can run from a clean output root without archived fits, that skipped work is recorded as deferred and that the comparison manifest contains only intended outputs. Re-estimate storage and time from this selection.

### Existing full campaign

Use this only to reproduce the full programme. The existing five stages cover all 23 models and all registered sensitivity arms. A fits the nine publication models. B adds the other fourteen. C and D include development sensitivities, lag investigations and recovery. P includes the historical comparisons. The September workstation estimates for that programme do not describe the reduced plan. TD fits run alone and held-out validation can dominate the total.

After reviewing stage P, the study owner decides whether to publish the selected reports and comparison book under the [publication rules](full-refit.md#3-render-and-compare).

## 1. Provision the VM

- **Size.** The default five-fit DS pool needs at least 32 vCPUs. Use at least 128 GB of RAM and measure free memory throughout the run; more RAM gives room for staged outputs and peak allocation. TD fits run alone. The September workstation runs measured peaks of 27–28 GB for several TD models; those measurements are not upper bounds. Prefer x86_64. On aarch64 (the data-science fleet's `Standard_E32pds_v6` tier), the `vg15 fallback-dispersion` arm has failed numba compilation; rerun it with `--nutpie-backend jax` if it does.
- **Disk.** Put the output root on an attached managed disk, mounted at `/data` on the fleet image, never on `/scratch` (wiped on deallocation) or a network filesystem (traces are HDF5). Estimate storage from `campaign.sh plan A B C D P` and recent outputs for the same models and sampling effort. Include sensitivity fits, recovery inputs and fits, held-out folds, the previous cycle and promotion copies. The September average trace sizes in the [full-refit runbook](full-refit.md#surviving-a-full-disk) are starting estimates, not a complete campaign budget. Staging and promotion rename within the output root, so it must be one filesystem.
- **Swap.** The fleet image ships with none, and the 2026-08-13 run lost four fits to one overrun because of it. Add a backstop on the local NVMe before the first fit:

  ```bash
  sudo fallocate -l 128G /scratch/swapfile && sudo chmod 600 /scratch/swapfile
  sudo mkswap /scratch/swapfile && sudo swapon /scratch/swapfile
  sudo sysctl -w vm.swappiness=10
  ```

- **Lingering.** `sudo loginctl enable-linger $USER`, so the campaign's systemd scope survives the SSH session.
- **Tools.** The fleet image provides `uv`, Python, Node.js, Quarto with TinyTeX, Pandoc, Graphviz and PowerShell 7 as `pwsh`. Install pnpm as described in the [environment guide](environment-locks.md#install-the-documentation-tools). Check rather than assume the report fonts: Noto Sans, Noto Sans Mono and Noto Sans Math. Install the Azure CLI if absent.
- **Credentials.** `az login --use-device-code` as the person publishing. On the fleet VM, the managed identity has no write role on the container. `vm.env` sets `AZURE_TOKEN_CREDENTIALS=dev` to restrict discovery to developer credentials, including the Azure CLI session. This does not guarantee which developer credential is selected; confirm the active identity has the required container permissions before uploading.

## 2. Tag the cycle

From the main checkout, once every change meant for the cycle has merged:

```bash
git tag fits/2026-10-02 origin/main
git push origin fits/2026-10-02
```

The tag marks the commit the cycle launches from. Keep earlier tags unchanged. Anything that lands on `main` afterwards waits for the next cycle, unless it changes nothing hashed or validated (see the full-refit runbook's section 5).

## 3. Bootstrap

Copy `scripts/vm/bootstrap.sh` to the VM, or fetch it from the tag, and run it with the tag:

```bash
curl -fsSLO https://raw.githubusercontent.com/dseinternational/vocabulary-growth/fits/2026-10-02/scripts/vm/bootstrap.sh
bash bootstrap.sh fits/2026-10-02 --output-root /data/vocabulary-growth --with-tests
```

It checks the architecture, cores, memory, swap, lingering, the output root's filesystem and free space, the tools and the fonts. It then clones the repository detached at the tag, installs the locked environment, prepares the data, clears matplotlib's font cache and runs the fast tests. Finally it writes `~/.config/vocabulary-growth/vm.env`. That file lives outside the clone deliberately: an untracked file in the clone would mark every fit dirty and unpublishable. Fix whatever it reports and rerun it until it ends with `Ready`.

### Seeding fits made elsewhere

Fits made from the same tag on another host, from a clean checkout with the locked environment, can be copied into the output root before launch. Copy each model's whole directory under `models/`. Then confirm them from the clone with `uv run python scripts/check_fit.py <models> --config rep --purpose resume`. The signature records source hashes and package versions, not the platform, and resume validation reads every file relative to the fit directory. A seeded fit that validates is skipped by its refit step, and one that does not is refitted.

## 4. Plan and launch

The commands illustrate the existing full campaign. For the paper, check the printed commands against the [reduced plan](#what-a-campaign-runs) before launch. The stage letters alone cannot tell you which models will run.

```bash
cd ~/vocabulary-growth-2026-10-02
scripts/vm/campaign.sh plan A B C D P      # every step, and whether it is done
scripts/vm/campaign.sh launch A            # or: launch A B C D P
scripts/vm/campaign.sh status
tail -f /data/vocabulary-growth/campaign/fits-2026-10-02/campaign.log
```

`launch` detaches the run with `setsid` into its own systemd scope with `OOMPolicy=continue`, so an overrun elsewhere cannot tear it down and a closed session does not stop it. Each step's output is in `campaign/<tag>/logs/<step>.log`; the driver steps also keep their usual `replication-logs/`.

The campaign refuses to start a step from a checkout that is not exactly at a `fits/*` tag, or that is dirty. Steps run once: success leaves `<step>.ok`, and `run` or `launch` after an interruption resumes from the first step without one. A failed step leaves `<step>.failed` and its log, and the stage carries on with independent steps. Rerunning retries only the failed and unfinished steps. Stage P checks the model pages, syncs the figure cache, prepares the figures and checks the report book on each pass. The render checkpoints reuse outputs when their inputs and files still match. If a comparison, model page or figure step fails, the campaign stops before rendering the book. A stage P comparison that has succeeded is not rerun, so after retrying a stage C or D step whose output it reads, delete its `.ok` (for example `P-sens-<model>.ok`) before rerunning stage P. The refit steps (A, B) call `run_replication.ps1`, which itself skips any model with a complete, compatible fit, so a rerun after a partial failure refits only what is missing.

Pooled launches wait while available memory is below `VG_MIN_FREE_GB` (24 by default) and something is already running. `VG_POOL` (default 5) sets the DS pool width. Watch per-process memory with `pwsh scripts/memwatch.ps1 <logfile>`, and read `sudo dmesg -T | grep -i oom` before rerunning a failed step: an OOM kill, collateral scope teardown and a convergence failure all look alike in a status line.

## 5. Escalations

A step that fails the convergence gate needs a decision, not a blind retry. The known cases:

- **VG09** (historical replication only) has needed `refit_hightune.py vg09 --tune 12000 --draws 8000 --target-accept 0.97 --chains 6`. Run it from the clone. The rerun of stage B then skips VG09 as complete and compatible.
- **`vg15 dse-native-only`** missed the gate in September; it needs `refit_hightune.py vg15 --variant dse-native-only` with a setting justified by its diagnostics. A rerun of its step would refit it at `rep` over the escalated fit, so after a successful escalation mark the step done: `touch campaign/<tag>/C-arm-vg15-dse-native-only.ok`.
- **`vg15 fallback-dispersion`** on aarch64: `fit_sensitivity.py vg15 fallback-dispersion --config rep --nutpie-backend jax`, then mark the step done the same way.
- **VG11** carries a recorded R-hat exception; read its record before interpreting a gate failure.

Record every escalation and every manually marked step in the cycle's run record.

## 6. Prepare, then ask

Review the comparison inputs, robustness matrices and recovery results. The `us_03` profile is an in-sample check by month, age band and visit. Its expressive count combines spoken and signed words, so use only comprehension. Stage A renders model reports before these tables exist. Check that the affected pages were rendered again and that the synced cache and technical supplement show the reviewed caveats.

Obtain the study owner's publication decision. Upload only the approved pages by name (`upload.py <model> --config rep`) and publish the comparison book (`publish_comparison.py`). Use `--allow-caveats` only for reviewed and recorded caveats. Keep the technical book local and submit its PDF to the journal. Publishing can run on the VM or from a clean workstation checkout at the same tag with matching numerical libraries, definitions and data.

## 7. Bring the output root home, then tear down

Copy the whole output root, not only `models/`: `recovery/` holds every replicate's truth and synthetic frame, `comparisons/` the scored matrices, `failed/` the evidence for exclusions, `replication-logs/` and `campaign/` the run record. The workstation convention is `F:\projects\vocabulary-growth\<commit>\output` for the archive, and `D:\output\vocabulary-growth` for the working root that the next cycle's comparisons and the comparison book read. Verify the copy (file counts and sizes per directory) before deallocating the VM; the fleet's temporary disks are wiped on deallocation. Keep the managed output disk until the archive has been checked.
