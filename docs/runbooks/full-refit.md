# Reporting-quality refits

> [!NOTE]
> Drafted with assistance from Claude Code and OpenAI Codex. Revised with assistance from OpenAI Codex/GPT-6, Claude Code/Opus 5.5 and Claude Code/Opus 5.6.

Run full refits on a dedicated Linux VM from a clone pinned at the cycle's tag. The [VM runbook](vm-refit.md) covers provisioning, launch and resumption. For runs on the workstation, use a [pinned worktree](#5-running-a-cycle-from-a-pinned-worktree). Keep the pinned checkout available for validation and republication.

`scripts/run_replication.ps1` runs on Linux, macOS and Windows. It fits or resumes models, validates fits, runs comparisons and renders reports. See [which models a run covers](#which-models-a-run-covers) for the default scope.

For the paper follow the [reporting plan](../models/reporting-plan.md) and [revised campaign scope](vm-refit.md#what-a-campaign-runs). The driver's `-Scope` selects fits. Its comparison phase runs the comparisons that the comparison book reads: `compare_ds_td_trajectories.py`, `compare_ds_td_expressive.py` and `compare_ds_td_re.py`. `-HistoricalCompare` adds `loo_compare.py`, `loso_compare.py` and `compare_models.py`, which need fits of VG05 and VG07–VG10. For a fit-only run omit downstream phases as below.

## 0. Prerequisites

- Install the [locked environment](environment-locks.md) with `uv sync --locked`. On Windows PowerShell, set `$env:PYTHONUTF8 = '1'`.
- In each fresh worktree, generate the database and merged CSV with `uv run python scripts/prepare_data.py`.
- Install PowerShell 7, Quarto, Graphviz and the report fonts. Run `quarto check`. PDF output needs LuaLaTeX, which TinyTeX provides, and the model diagram needs Graphviz's `dot`.
- Commit changes before fitting and keep the checkout clean throughout the run. Use `-AllowDirty` only for development.
- Confirm free space on the output volume and archive the outgoing run. Budget for models, sensitivity variants, recovery replicates and temporary copies during promotion.
- Keep traces at `full` if recovery scoring, plot regeneration or leave-one-subject-out comparison will be needed. Check `DSE_VOCAB_GROWTH_TRACE_PERSISTENCE` as well as command-line settings.
- For uploads, configure `DSERESEARCH_BLOB_CONTAINER_URL` and the Azure credentials required by the upload path. The driver sets `AZURE_TOKEN_CREDENTIALS=dev` unless already set, so it can use a valid `az login`.

The `rep` configuration uses 6 chains, 6,000 tuning iterations, 6,000 retained draws per chain and a target acceptance of 0.95. Host-dependent parallel cores do not affect fit compatibility.

## 1. Fit

### Default (sequential, resumable)

Run from the repository root in PowerShell. Replace the example output path with the cycle's output root.

```powershell
$outRoot = 'D:\output\vocabulary-growth'
./scripts/run_replication.ps1 -Config rep -OutputDir $outRoot -ReplaceModelOfRecord -Scope publication -NoCompare -NoRender -NoUpload
```

`-ReplaceModelOfRecord` authorises deliberate replacement of a registered model's complete, clean reporting fit made under a different executable signature or at a higher tier. A same-signature fit at the same or a higher reporting tier can replace it without the switch. Keep `-NoUpload` when fitting the validation set. Authorise and select public reports separately under [Render and compare](#3-render-and-compare).

A model is skipped only when its lifecycle is complete and its definition, prepared data, sampling effort, implementation and source revision pass resume validation. The effort check ignores `cores`, and an adequately sampled high-tuning fit can satisfy a `rep` request.

Resume needs a full retained trace. It regenerates the prior predictive checks and posterior reports in the new fit directory. It links the retained trace into a temporary directory under the output root, or copies it there when linking is unavailable. A copy needs space for one extra trace until the pipeline finishes.

For a retained trace that needs its summaries rebuilt, `scripts/resume_from_trace.py` checks the definition, prepared frame, sampling metadata and implementation identity. A reporting-only correction or a registered convergence exception changes the package signature even when the sampled model is unchanged. After reviewing the complete code difference, record the reason for reusing those samples:

```bash
uv run python scripts/resume_from_trace.py vg11 /path/to/retained-fit --config rep --allow-implementation-change "Registered convergence exception only; sampled model unchanged"
```

This explicit override applies only to code changes with recorded source hashes and unchanged numerical library versions. Matching definitions and frames alone cannot rule out a changed likelihood. The command still rejects a changed definition or frame, missing provenance, and changed numerical libraries. It records the reason and both signatures. The new manifest describes the current reporting code and runtime, preserves the original sampling settings, and archives the retained manifest under `artefacts.retained_sampling_manifest`. Publication requires clean recorded checkouts for both the sampling and the regenerated reports.

### Reuse comparison and report outputs

Use `-NoFit` to run downstream phases on existing fits after validation. Use `-NoCompare`, `-NoRender` and `-NoUpload` to skip those phases. `-NoDescriptives` also skips data preparation, so run `prepare_data.py` first in a fresh checkout. See all switches with `Get-Help ./scripts/run_replication.ps1 -Full`.

The driver also records checkpoints for comparisons, model reports and books. A checkpoint is reusable only when its recorded inputs and every recorded output still match. Comparison inputs include the invocation, generating code, source files, data fingerprint and every fit in the output root, not only the recorded contributors. A comparison that skipped a missing or unusable fit therefore reruns when that fit appears or changes. Model-report inputs include templates, shared includes, summary tables, figures, the fit manifest, trace file metadata and the model's recovery and robustness files under `comparisons/`, so a page re-renders when one of those is written or changed. Report-book inputs include its included files, cached figures and tables, numerical environment and Quarto version. Fit validation still runs before downstream steps.

`-RenderOnFit` writes a render checkpoint, so the later render phase can reuse the same report. `-FreshReports` rebuilds comparisons, report figures and reports; `-Fresh` continues to control sampling separately. A report rendered successfully during fitting is reused in the later phase even with `-FreshReports`, unless its inputs have changed since. For one model, use `fit_model.py --render-only --force-render`. Use `prepare_report_figures.py --fresh` to regenerate descriptive, illustration and prior figures. Force figure preparation and rendering after changing installed fonts, because font files are not part of the checkpoints.

The book wrapper clears generated Quarto execution caches when included code, fitted inputs or the numerical environment change. Plain chapter edits retain Quarto's `freeze: auto` behaviour. Direct `quarto render` commands do not use these checkpoints.

### Batch failure semantics

A required-step failure stops downstream comparison and publication phases. Read the run log, `status.tsv` and the final `SUCCESS` or `FAILED` marker together. A launcher can return successfully while a detached child is still running, and a terminated driver may leave only `START` entries. Confirm process state before resuming.

The direct command `fit_model.py all` continues after per-model convergence or rendering failures, reports them and suppresses the batch upload. Other fitting exceptions abort it. A render failure leaves a completed fit available for `--render-only`.

### Which models a run covers

Explicit `-Models` takes precedence over `-Scope`.

| `-Scope`      | Coverage                                                                       |
| ------------- | ------------------------------------------------------------------------------ |
| `publication` | Default: models of record, TD references and unclassified candidates; 9 today. |
| `all`         | Every registered model, including development steps; 23 today.                 |

The nine publication-scope models comprise three models of record, four TD references and the unclassified VG25 and VG26. A candidate remains subject to full validation until the study owner assigns a role. See the [model inventory](../models/README.md#model-roles).

For a selected check use `-Models` to name its inputs. For example, repeating the historic comprehension age-limit comparison requires `-Models vg10,vg19,vg20` on compatible data and code. Use `-Scope all` only for a deliberate full replication. The parallel recipe below describes that option.

### Parallel fitting

**Full-registry replication only.** On the workstation, prepare data and set `$outRoot` as in the default recipe. Run the Down syndrome (DS) pool and the typically developing (TD) pass one after the other.

- **DS models** (`vg01 vg02 vg05 vg07 vg08 vg09 vg10 vg14 vg15 vg16 vg19 vg20 vg22 vg24 vg25`): allow up to five concurrent fits on 32 cores.

  ```powershell
  ./scripts/run_replication.ps1 -Config rep -OutputDir $outRoot -ReplaceModelOfRecord -MaxParallel 5 -NoDescriptives -NoCompare -NoRender -NoUpload -Models vg01,vg02,vg05,vg07,vg08,vg09,vg10,vg14,vg15,vg16,vg19,vg20,vg22,vg24,vg25
  ```

- **TD models** (`vg03 vg04 vg11 vg12 vg13 vg21 vg23 vg26`): run one fit at a time, without another fitting batch on the machine.

  ```powershell
  ./scripts/run_replication.ps1 -Config rep -OutputDir $outRoot -ReplaceModelOfRecord -MaxParallel 1 -NoDescriptives -NoCompare -NoRender -NoUpload -Models vg03,vg04,vg11,vg12,vg13,vg21,vg23,vg26
  ```

The two lists cover the registry without overlap. `tests/test_runbook_model_lists.py` checks them. After both fit-only passes complete, select the required downstream phases with `-NoFit` and use `-Scope all` if those phases need all registered models.

At `-MaxParallel` above one, the driver sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `NUMBA_NUM_THREADS` to one unless already set. This prevents each chain from starting its own large numerical thread pool. Check existing environment values. Budget by concurrent fits times chains and measure actual load. These variables do not control every thread nutpie creates.

`-MinFreeGB`, default 16, delays a new launch when available memory is below that floor and another fit is running. Fits can peak during post-sampling assembly, so sampling memory alone is not a safe budget. Data loading must remain read-only; a read-write DuckDB connection can block concurrent fits.

The 2026-09-08 Windows run measured these per-process peaks with `full` traces:

| Model | Peak memory | Fit time |
| ----- | ----------: | -------: |
| VG11  |       27 GB | 3 h 59 m |
| VG12  |       12 GB |     54 m |
| VG13  |       27 GB | 1 h 42 m |
| VG21  |       28 GB | 1 h 45 m |
| VG23  |       27 GB | 1 h 36 m |

These measurements describe that run. They are not upper bounds or evidence that concurrent TD fits are safe. The much larger pre-August memory figures describe engines that stored observation-sized deterministic arrays. See the [memory investigation](../../notes/202609071440-td-fits-on-96gb-hardware.md).

### The output root

The driver option `-OutputDir` and the Python option `--output-dir` override `DSE_VOCAB_GROWTH_OUTPUT_DIR`. The default is the checkout's `output/` directory. Confirm the resolved path in the run log. The workstation uses `D:\output\vocabulary-growth` for current outputs and `F:\projects\vocabulary-growth\<commit>\output` for archives.

Keep `.staging`, `.previous` and `models` on one local filesystem. Atomic promotion uses a rename and cannot cross volumes. A manual archive copy is separate from promotion; finish and verify it before treating it as complete.

### Archiving a run's output root

Copy the whole output root and record the destination and source commit. Retain:

| Directory           | Contents                                                                          |
| ------------------- | --------------------------------------------------------------------------------- |
| `models/`           | Traces, summaries, manifests and model reports.                                   |
| `recovery/`         | Truth draws, simulation metadata and synthetic frames.                            |
| `comparisons/`      | Recovery and sensitivity matrices, population contrasts and out-of-sample checks. |
| `failed/`           | Failed or quarantined fits and evidence for excluding them.                       |
| `replication-logs/` | Driver logs, status records and per-model errors.                                 |

Copying only `models/` loses the data needed to score recovery studies. A posterior-derived truth may be reconstructed from the exact source trace and recorded draw, but this does not replace an archive and does not cover prior-derived truth.

### Surviving a full disk

Budget per fit, using recent outputs from the same model and sampling configuration. In the 2026-09-04 round, 40 fits occupied about 218 GB at `full`. Means were 6.6 GB per reporting model, 3.8 GB per sensitivity fit and 5.0 GB per reporting recovery fit. VG11 was a 24.6 GB outlier. These averages exclude many registered variants and do not estimate a complete new study.

Allow temporary space for each concurrent fit's staged output and previous version. Check free space before launching, not just the volume's capacity. Archive an old cycle before reducing trace content needed by later work.

`compact` omits scaled random effects. `minimal` also omits log likelihood and posterior predictive draws. Observation-sized deterministic arrays are omitted at every tier. The tiers leave posterior sampling unchanged, but reduced storage blocks some later analyses. Preserve `full` for every model that needs recovery scoring, `regenerate_plots.py` or `loso_compare.py`, including the headline recovery set VG20, VG12 and VG15.

To inspect possible savings on existing traces:

```bash
uv run python scripts/compact_traces.py --dry-run
```

Review the selected files and required exclusions before running without `--dry-run`. Compaction needs room on the fit volume for a reduced trace and a copy of the other fit files. It promotes the reduced trace and its updated manifest together. Fitting, compaction, rendering and plot regeneration take the same per-model lock when they write to that directory.

### Surviving an OOM: precautions before launching the memory-heavy models

An out-of-memory failure can occur after hours of sampling. Keep the TD pass separate from other fitting batches and monitor per-process memory with `scripts/memwatch.ps1 <logfile>`. Machine-wide used memory includes file cache and can overstate a fit's footprint.

Leave the workstation's system-managed page file enabled. On Linux, confirm adequate swap and use separate process scopes for independent jobs. A scope-level memory failure can terminate otherwise healthy co-running fits. Choose swap and memory limits for the host; the old run's allocation is not a portable recipe.

Launch long runs in a terminal or scheduled task that outlives the controlling session. A background command owned by an agent session may die with that session. On Linux, check system logs for memory failures; on Windows, inspect allocation errors in the fit log. Distinguish resource failure from convergence failure before changing sampler settings.

### Reporting age caps, and what `regenerate_plots.py` can and cannot fix

The policy is in `reporting_ages.py` and the [inventory](../models/README.md#reporting-ages-6-monthly-tables-whole-month-companions). Check generated tables and figures, including age labels embedded in column names.

`regenerate_plots.py` reruns the plot stage only and requires a compatible `full` fit. It cannot repair stale summary-stage output or bypass a changed definition. `--render-only` restages the Quarto source and includes but reads the CSVs already on disk. Set reporting caps before fitting and use `tests/test_reporting_age_policy.py` to check outputs when available.

For the bivariate random-effect and joint engines, `regenerate_plots.py` also reruns the posterior predictive from the sampling seed. That reproduces the stored draws only on the fit's own numerical stack. The script therefore compares the rerun draws with the stored ones and refuses the model if any differ, naming what has changed since the fit. Every write, including the prior-density figures and the model graph, is staged and copied into the fit directory only when the whole redraw succeeds.

VG09 already includes a new child's comprehension and spoken-share effects in its predictive figures and summary tables. To redraw its figures from a compatible full reporting fit, run `uv run python scripts/regenerate_plots.py vg09 --config rep`. To rebuild its summary tables from a retained trace, use the [resume procedure above](#default-sequential-resumable).

### Do not edit tracked files while a fit is launching

The manifest records source state after data preparation, before the expensive fitting stages. A modified tracked file, including documentation, or an untracked file can mark the fit dirty. Resume and publication also check source compatibility. Keep the checkout unchanged for the whole run rather than relying on the timing of one snapshot.

### Config choice for the full-data TD models

Start at `rep` and assess the actual diagnostics. The old `rep-lite` recommendation concerned pre-hierarchy models and is superseded. High tuning is an explicit sampling override, not a named `rep-hightune` configuration:

```bash
uv run python scripts/refit_hightune.py vg11 --tune 12000 --draws 8000 --target-accept 0.99 --chains 6
```

Use a setting justified by the failed diagnostics and record it. The script writes to the selected model's normal output directory, so archive evidence needed from the earlier attempt first. It accepts `--variant` for a registered sensitivity and `--output-dir` for another root.

### Required data-handling sensitivities

For the paper keep the two standing checks on VG15 and VG24. While VG20 lacks the corresponding registered variants, retain VG10 as the comparator for these data rules and for the `u-anchor-broad` prior check. Fit its baseline explicitly. A VG10 sensitivity measures dependence in VG10 alone. To claim the VG20 result is robust to the same choice, test it directly on VG20. If those checks transfer, reconsider the need for VG10 before the next cycle.

```bash
uv run python scripts/fit_sensitivity.py vg10 us01-masked-production-reinstated --config rep
uv run python scripts/fit_sensitivity.py vg15 us01-masked-production-reinstated --config rep
uv run python scripts/fit_sensitivity.py vg10 dse-native-only --config rep
uv run python scripts/fit_sensitivity.py vg15 dse-native-only --config rep
uv run python scripts/fit_sensitivity.py vg24 us01-masked-production-reinstated --config rep
uv run python scripts/fit_sensitivity.py vg24 dse-native-only --config rep
uv run python scripts/fit_sensitivity.py vg10 u-anchor-broad --config rep
```

`us01-masked-production-reinstated` restores production masked by both the implausibility and same-day disagreement rules. The narrower `us01-implausible-reinstated` variant leaves the latter rule active. The [Edgin audit](../../notes/202607261245-edgin-duplicated-outcome-records.md) records why both judgements matter. Check that the variant changes its prepared frame as intended; a zero change requires investigation.

`dse-native-only` probes the 810-item reference assumption by retaining complete DSE forms. Since the 2026-09-15 short-form correction, `ie_02` is excluded. The dated frame check retained 153 rows and excluded 1,633 at that preparation stage. Those counts are not a subtraction from the final baseline frame because further filters follow. Recompute them after data-rule changes. VG15 then has only `uk_02` as a cross-tabulation source, so this arm cannot resolve between-study association differences.

VG15's `tau-psi-narrow` and `tau-psi-wide` variants vary association pooling. `psi-drop-es01` and `psi-drop-uk07` remove association cells while retaining marginal data. Their results still need checking; unchanged input marginals do not guarantee unchanged posterior trajectories.

### `vg15 fallback-dispersion` and nutpie's numba backend

This variant failed compilation on Linux aarch64 in the September run. It compiled there under numba in the [December campaign](../../notes/202612131500-refit-campaign-fits-2026-12-12.md#escalations-415-item-33). If the failure recurs, use:

```bash
uv run python scripts/fit_sensitivity.py vg15 fallback-dispersion --config rep --nutpie-backend jax
```

The backend changes compilation, not the model's posterior distribution, and is recorded in `runtime.nutpie_backend`. Use the default unless a measured compiler problem requires the alternative.

## 2. Verify convergence

Read unrounded diagnostics. The usual thresholds are maximum R-hat 1.01, minimum effective sample size 400, no divergent transitions and energy BFMI at least 0.3. R-hat and effective sample size assess sampling agreement and information; divergences and BFMI flag other sampling problems. The pipeline distinguishes hard failures from caveats and narrowly documented exceptions. Read the fit's actual verdict rather than inferring it from a rounded banner.

A repeated run may have different diagnostics and posterior summaries because sampling is numerical and stochastic. Compare estimates relative to their uncertainty as well as checking convergence. An earlier successful run does not excuse a new failure.

### Known ridge: the understood-GP block

Trend, Gaussian process and random effects can be difficult to separate. If the failed parameters belong to that block, inspect their chains and consider more tuning. A 12,000-tune, 8,000-draw run at target acceptance 0.97 resolved VG09's September 2026 failure. That is evidence for a possible remedy, not a guarantee for another model.

VG11 also has a recorded amplitude/length-scale exception and a subsequent amplitude-prior change. Read the [exception record](../../notes/202609160500-vg11-length-scale-exception.md) and [prior decision](../../notes/202609161440-vg11-eta-sigma-0.4.md) before interpreting its gate. Do not widen an exception solely to pass a fit.

## 3. Render and compare

Use the [campaign plan](vm-refit.md#what-a-campaign-runs) to select comparisons. The driver runs the substantive ones by default. Generate any others that the plan selects with their own scripts. Validate them before syncing them into the report cache. Do not delete a comparison manifest to bypass a failed check. Regenerate the affected comparison or use a separate provisional output root.

Some model reports use extra files after fitting. The second command below applies only when revisiting VG22.

```bash
uv run python scripts/prior_vs_posterior.py --table --model vg20 --model vg15
uv run python scripts/emit_factor_correlation.py <output-root>/models/<VG22-directory>
```

Then render each required model with `fit_model.py <model> --config rep --render-only`. This refreshes its template and shared includes without resampling. Render again after recovery or sensitivity comparisons are written, because model pages read their recovery and robustness tables at render time.

After the required comparisons have been generated:

```bash
uv run python scripts/sync_report_figures.py --config rep --output-dir <output-root>
uv run python scripts/prepare_report_figures.py
uv run quarto render docs/report
```

The experimental singleton-quadrature path cannot pass strict sync or publication. Its numerical error is not validated across the required parameter range; keep explicit child effects for reporting.

Use the documented `--allow-caveats` path only for fits whose limitations have been reviewed and recorded. `--allow-provisional` is for local development, not publication. Publication validation follows catalogue roles; a failing development model can be skipped, while a failing unclassified candidate blocks sync.

Use `scripts/publish_comparison.py` to stage, render, upload and verify the comparison book. Before staging, it requires current comparison code and output hashes, input provenance and compatible registered reporting fits with complete diagnostics. `--config` selects the reporting configuration, with `rep` as the default. `--allow-caveats` permits recorded convergence caveats, including a matching registered R-hat exception, under the same policy as model publication. It does not waive missing diagnostics, an unregistered R-hat failure or failed effective sample size checks. Review and disclose any accepted caveats in the comparison report. For example, use `--config rep-lite --allow-caveats` for a reviewed run using that configuration and policy.

Comparison signatures include the package, the generating script and its recursively discovered local static imports. They use the same comment and docstring filter as fit signatures. Changing an unrelated script does not invalidate a comparison. A generator that loads local helpers dynamically needs an explicit provenance extension before using those helpers for published results.

Sensitivity, recovery and exploratory subdirectories need their own validation paths and are not imported into the comparison book as unverified inputs. The age-at-word-count experiments write to `comparisons/experiments/age_at_word_count/`. Move or archive any older, unclaimed copies in the comparison root before publication; the publisher does not silently discard them. `--no-render` requires a saved receipt matching the current inputs, report source, HTML and local assets. It is a publishing command, not a local-preview command. `--run-id` updates an existing publication.

**Do not upload traces to the public container.** Leave `--include-traces` off; traces contain observation-level data and identifiers. Use designated internal or local storage for trace archives.

**Choose public reports by name.** The planned pages are VG11, VG12, VG15, VG20, VG21, VG23 and VG24. Publish a comparator only when it supports a stated claim and has passed review. The driver uploads all selected models if uploads are enabled, including candidates in the default fit scope. Keep `-NoUpload` for that batch and use `scripts/upload.py <model> --config rep` for each approved page.

**Do not upload the technical report book.** Submit its PDF to the journal as the paper's supplement ([#415 item 1.4](https://github.com/dseinternational/vocabulary-growth/issues/415#issuecomment-7479814046)). Render the book from the current synced cache and inspect placeholders and caveats before publication.

### Rendering without an activated environment

`fit_model.py` pins `QUARTO_PYTHON` to its interpreter. For a direct book render, use the project environment and explicitly pin the interpreter if Quarto resolves a different kernel. In PowerShell:

```powershell
$env:QUARTO_PYTHON = uv run python -c 'import sys; print(sys.executable)'
quarto render docs/report
```

On a POSIX shell:

```bash
export QUARTO_PYTHON="$(uv run python -c 'import sys; print(sys.executable)')"
quarto render docs/report
```

Read render warnings and confirm that every expected chapter and asset exists. Earlier Quarto runs returned success despite missing chapters.

### `freeze: auto` does not track `{{< include >}}`

The technical report uses `freeze: auto`. A chapter's cache may survive changes to a file it includes. Find the dependent chapters, remove only their generated frozen results and render again. Changes to fitted inputs also require a fresh execution; a source-only cache cannot establish that the numbers are current.

## 4. Completion checklist

- [ ] Every model required by the chosen scope has a complete, compatible fit and the required sampling effort.
- [ ] Diagnostics pass, or a permitted exception or caveat is recorded and disclosed through the appropriate validation purpose.
- [ ] Required sensitivities, recovery checks and comparisons use the intended data and fit revisions.
- [ ] Model reports, report cache and comparison book are current; chapters, figures and links have been inspected.
- [ ] Publication includes only authorised outputs and all referenced assets.
- [ ] The whole output root is archived, and a dated run record gives the commit, configuration, incidents, caveats and archive location.

## 5. Running a cycle from a pinned worktree

Everything that ties a fit to a checkout is per working tree: the executable-code signature (from the tree the package is installed from), the recorded commit and dirty flag, the registered definitions, the raw-data fingerprint, the prepared-frame hash, `data/vocabulary.duckdb` and the report figure cache. Only the output root is shared between checkouts. So the cycle runs from its own worktree, and the main checkout stays free for development, pull requests and CI. This replaces the earlier rule that nothing could be merged from the first fit until the set was published ([#362](https://github.com/dseinternational/vocabulary-growth/issues/362)).

### Tag and create the worktree

Tag the commit the cycle launches from as `fits/YYYY-MM-DD`, using the launch date (study owner, 2026-10-01). The tag marks where the fits came from; it does not move when the worktree is later advanced. Then create a detached worktree at the tag and give it its own environment and data:

```powershell
git tag fits/2026-10-01 <commit>
git push origin fits/2026-10-01
git worktree add ..\vocabulary-growth-fits fits/2026-10-01
cd ..\vocabulary-growth-fits
uv sync --locked
uv run python scripts/prepare_data.py
pnpm install --frozen-lockfile
```

The worktree's own `.venv` holds an editable install of the pinned tree, so the signature the fits record, and the one later validation compares against, are the pinned tree's.

### Run the whole cycle from the worktree

Run the driver, the comparisons, the sync, the book render and every upload from the worktree, with `-ReplaceModelOfRecord` on the fitting passes. Never sync or publish the cycle's set from the main checkout: its code may have moved, and validation would refuse the fits.

### Keep development fits out of the shared output root

In the main checkout, set a different output root for any fit, for example `$env:DSE_VOCAB_GROWTH_OUTPUT_DIR = 'D:\output\vocabulary-growth-dev'` in that shell, or pass `--output-dir`. A model's output directory carries no tier and no commit, and even an unpromoted provisional fit of a registered model blocks the cycle's sync. Two guards back up the convention:

- `fit_model.py` refuses at launch, and again at promotion, to replace a fit of record made under another signature or at a higher tier, unless `--replace-model-of-record` is given.
- Each comparison-manifest entry records the generating checkout's commit and dirty flag beside its code signature. A strict sync and `publish_comparison.py` refuse an entry from a dirty checkout or under another signature, so a comparison regenerated from the development checkout cannot pass as part of the pinned set.

### Advancing the worktree

A commit that changes nothing hashed or validated can be brought into the worktree, and the set stays publishable. That covers notes, documentation, report prose and templates (`.qmd`), and tests. Bring it in with `git -C ..\vocabulary-growth-fits checkout <commit>`, then confirm from the worktree:

```powershell
uv run python scripts/check_fit.py vg11 vg12 vg15 vg20 vg21 vg23 vg24 vg25 vg26 --config rep --purpose publish
```

Review every reported error before proceeding. The `--allow-caveats` paths disclose recorded soft-tier caveats; they do not bypass definition, data or executable-signature errors. Re-render validated fits with `--render-only`. Follow the publication decision in section 3 before uploading. A change to a registered definition, loader rule or prepared data can require new samples. Other executable changes under `src/vocab_growth/` also change the fit signature; comments and docstrings do not, but strings inside `raise` or `print` do. The default validation refuses old signatures. A reviewed code-only change can use the recorded resume override described in section 1 when the sampled model and numerical libraries are unchanged. A changed numerical library requires a refit. A comparison generator or one of its local imports changing requires regeneration of that comparison; it does not by itself require resampling unchanged model fits.

### What the worktree does not separate

On a dedicated VM the clone at the tag is the pinned tree, and nothing below applies. When a cycle does run on the workstation, the machine is shared. Fits in the worktree, slow tests and any local fits in the main checkout compete for the same cores, and they share the per-user PyTensor compile cache (`%LOCALAPPDATA%\PyTensor`), which has raced after a library upgrade before. The study owner's rule still applies: nothing else runs on the workstation during a refit. The worktree makes editing, review and merging possible during a cycle, not concurrent computation.

When the set has been superseded, remove the worktree with `git worktree remove ..\vocabulary-growth-fits`. Keep the tag.
