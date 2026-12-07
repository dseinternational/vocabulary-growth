# Agent instructions

> [!NOTE]
> Maintained with assistance from OpenAI Codex/GPT-6 and Claude Code/Opus 5.5.

Keep this file, `CLAUDE.md` and `.github/copilot-instructions.md` identical. Update all three together.

## Project and reading guide

This exploratory study estimates words understood, spoken and signed by children with Down syndrome, how the counts relate and how they vary between children. Describe findings as associations. Describe individual predictions as distributions of possible counts.

The Python package is `src/vocab_growth/`. Reports use Quarto (`.qmd`).

- [Model inventory](https://github.com/dseinternational/vocabulary-growth/blob/main/docs/models/README.md) for structures, reporting roles, interpretation and registration.
- [Prior guide](https://github.com/dseinternational/vocabulary-growth/blob/main/docs/models/PRIORS.md) for assumptions and calibration.
- [Data guide](https://github.com/dseinternational/vocabulary-growth/blob/main/data/readme.md) and source records for provenance and measurement limits.
- [Full-refit runbook](https://github.com/dseinternational/vocabulary-growth/blob/main/docs/runbooks/full-refit.md) for fitting, validation and publication.
- [Notes index](https://github.com/dseinternational/vocabulary-growth/blob/main/notes/README.md) for dated evidence. Check successor notices and current guides before applying a note's advice.

The twenty-three registered models are `VG01`-`VG16` and `VG19`-`VG26`, excluding retired VG06. VG17 and VG18 are unregistered prototypes. Check `MODEL_REGISTRY` for definitions, `models.catalogue.CATALOGUE` for reporting roles and fit validation for publication eligibility.

## Environment and checks

Set `PYTHONUTF8=1` on Windows. Sync the locked environment and prepare data before testing in a fresh checkout.

```bash
uv sync --locked
uv run python scripts/prepare_data.py
```

Follow the [contribution checks](https://github.com/dseinternational/vocabulary-growth/blob/main/CONTRIBUTING.md#checks-before-opening-a-pull-request). Run both pytest sets before pushing engine changes. Mark slow tests sharing an expensive fixture with `xdist_group`. Tests use Matplotlib's Agg backend and suppress routine reporting figures. Mark tests that check those outputs with `emits_reporting_artefacts`.

The [environment guide](https://github.com/dseinternational/vocabulary-growth/blob/main/docs/runbooks/environment-locks.md) covers supported platforms, documentation tools, rendering fonts and CI work selection. Refresh locks only for intentional dependency changes. Keep scientific dependency floors in `dse-research-utils`.

## Data rules

`prepare_data.py` generates `data/vocab_data_merged.csv` and `data/vocabulary.duckdb`. The Wordbank by-child export supplies the typically developing (TD) pool. To rebuild and verify the Edgin Down syndrome source, run `uv run python scripts/build_us01_source.py --verify`.

Before changing an exclusion, read its constant's docstring in `data_utils.py` and the source record. Preserve deterministic row sorting before masking because `analysis_frame_hash` includes row order. `vocab_growth.analysis_frames` rebuilds prepared frames without fitting.

- Down syndrome administrations above a form's registered age window are admitted. An early-vocabulary form can be appropriate for an older child.
- Mask only comprehension when it falls below `max(produced, spoken)`. Use that maximum because speech and signing can overlap. Keep equal counts.
- Treat `ie_02` as a partial DSE form (Checklists 1 and 2, ceiling 476 on the 810-word reference scale). Mask the partial baseline wave in `ie_01`.
- Preserve each definition's language scope. Hierarchical TD references include English, Italian and European Spanish. VG03 and VG04 are English-only.

## Fitting and reporting

```bash
uv run python scripts/fit_model.py vg20 --config dev
uv run python scripts/fit_model.py vg20 --config rep --render
uv run python scripts/fit_model.py vg20 --config rep --render-only
```

`all` selects every registered model. `dev` is the default. Reuse completed fits with `--render-only`, including after a render failure. Use `--force-render` to rebuild a model report or the driver's `-FreshReports` to rebuild downstream outputs. See the full-refit runbook for phase selection and sampling configurations.

Fits go to `<output-root>/models/<model-name>/`. `--output-dir` overrides `DSE_VOCAB_GROWTH_OUTPUT_DIR`, then the checkout's `output/` is the fallback. Fit, sensitivity, sync and upload commands share this rule. The report cache stays at `docs/report/figures/`.

Keep development fits in a separate output root. At launch and promotion, the fit protects complete, clean reporting fits made under another executable signature or at a higher tier. For a deliberate replacement, use `--replace-model-of-record` or the driver's `-ReplaceModelOfRecord`. Full campaigns run from their `fits/YYYY-MM-DD` tag on a dedicated Linux VM. See the [VM runbook](https://github.com/dseinternational/vocabulary-growth/blob/main/docs/runbooks/vm-refit.md).

`--trace-persistence` overrides `DSE_VOCAB_GROWTH_TRACE_PERSISTENCE`. Keep the default `full` for recovery scoring, `loso_compare.py` and `regenerate_plots.py`. The full-refit runbook lists what `compact` and `minimal` omit. The manifest records omissions under `artefacts.trace`. Use `posterior_recompute` to rebuild observation-sized deterministic arrays, which all tiers omit.

Use `--nutpie-backend jax` if VG15's `fallback-dispersion` arm fails to compile under numba on Linux aarch64. The flag overrides `DSE_VOCAB_GROWTH_NUTPIE_BACKEND`. See the [parameter recovery runbook](https://github.com/dseinternational/vocabulary-growth/blob/main/docs/runbooks/parameter-recovery.md) for model selectors, truth and resume options. Score only converged replicates and treat results from a few replicates as spot checks.

Prepare report assets in this order:

```bash
uv run python scripts/sync_report_figures.py --config rep
uv run python scripts/prepare_report_figures.py
```

Sync validates fits and comparisons before copying figures and tables. Use `--allow-provisional` for local inspection. Check for labelled placeholders after figure preparation. Follow the runbook's publication rules for model reports and the comparison book. Do not upload the technical report book. Its PDF goes to the journal as the paper's supplement. Exclude traces from public uploads.

## Fit compatibility and provenance

Keep these checks distinct:

- The serialised definition records graph, data, reporting and identity fields. Differences fail unless a tested `fit_identity.BACKFILL_DEFAULTS` entry establishes the exact old default behaviour.
- The prepared-frame hash records rows, values and order. A matching frame can explain a changed raw-data fingerprint when another population's input changed.
- The executable signature hashes the package's Python AST, excluding comments and docstrings, and records numerical-library versions. Resume, strict sync and publication enforce it. Rendering and provisional sync do not; `expected_implementation=None` skips that check.
- Lifecycle, sampling quality and clean source checks establish whether a fit is complete and suitable for its intended use.

For a reviewed code-only change with unchanged numerical libraries, `resume_from_trace.py --allow-implementation-change REASON` records why samples remain valid. It retains original sampling provenance and records current reporting provenance. Publication checks both checkouts for uncommitted changes. Matching definitions and frames alone cannot exclude a changed likelihood.

Trace consumers use `fit_consumers` for definition and data compatibility. `--allow-stale-fit` explicitly reports bypassed checks. New consumers and comparison writers must join their coverage registries or record a justified exemption. Comparison manifests identify contributing fits or input data.

## Model code and writing conventions

Wrappers select definitions and dispatch to shared engines. Put statistical definitions in `models/definitions.py` and engine and reporting declarations in `models/catalogue.py`. Keep engine identity out of the serialised statistical definition. Follow the inventory's registration checklist.

Engines expose `build_model_graph` separately from reporting. Shared helpers build observations, effects, age functions and likelihoods. Most counts use Beta-Binomial likelihoods; signing cross-tabulations use Dirichlet-Multinomial likelihoods. Engines can use different study references and prediction targets. Use `reporting_ages` and `intervals` for reporting policy and [REPORT_STYLE.md](https://github.com/dseinternational/vocabulary-growth/blob/main/docs/models/REPORT_STYLE.md) for report wording.

Figure colours come from `dse_research_utils.plot.styles`, named by role. Words understood, spoken and signed take `CHART_COLOURS[0]`, `[1]` and `[2]`, as `"C0"`, `"C1"` and `"C2"` do. Down syndrome, typically developing and their difference take `[0]`, `[2]` and `[1]`. The design language allows six categorical colours, so a figure with more groups needs an explicit matplotlib palette. Annotation text and reference lines with meaning, such as zero or equality, use `MUTED_TEXT_COLOUR`; `LINE_COLOUR` is for hairlines.

Every Python source file starts with:

```python
# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
```

Use Ruff for Python style and imports. The configuration ignores `E501` and `E741`. Commit notebooks as Jupytext percent-format `.py`. Use British English and one line per prose paragraph, with blank lines between paragraphs. Use Conventional Commits and put issue-closing references in the commit body or pull-request description.

Identify the actual AI tool and model near the top of assisted documents, pull requests, issues and comments. Preserve earlier attribution. For Markdown:

> [!NOTE]
> Drafted or revised with assistance from OpenAI Codex/GPT-6.

For Quarto:

```text
::: {.callout-note}
Drafted or revised with assistance from OpenAI Codex/GPT-6.
:::
```
