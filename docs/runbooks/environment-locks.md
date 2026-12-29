# Reproducing the software environment

> [!NOTE]
> Revised with assistance from OpenAI Codex/GPT-6, Claude Code/Opus 5.5 and Claude Code/Opus 5.6.

Install `uv` on Linux x86-64 or ARM64, Apple Silicon macOS, or native Windows x86-64. The lock covers CPU installations. GPU drivers and CUDA depend on the host. On Windows PowerShell, set `$env:PYTHONUTF8 = '1'` for Unicode console output.

## Create an environment from the lock

```bash
uv sync --locked
uv run python scripts/prepare_data.py
uv run pytest
```

`uv` installs Python from `.python-version` and packages from `uv.lock` into `.venv/`, with an editable install of the current checkout. Use `--locked` for CI and replication so a stale lock fails without a dependency update. `uv run` needs no manual activation.

`pyproject.toml` declares the project's dependencies and extras. Scientific version floors come from `dse-research-utils`. The lock records exact package versions and hashes, including the Git commit of the shared library.

### Tools for rendering

- **Fonts.** Figures, model graphs and reports use Noto Sans for text and Noto Sans Math for equations, and reports use Noto Sans Mono for code. Install all three wherever figures or reports are rendered: from Google Fonts on Windows, `fonts-noto-core` on Debian and Ubuntu, or the `font-noto-sans`, `font-noto-sans-math` and `font-noto-sans-mono` casks on macOS. Use the static faces, because the PDF formats name each weight and style they use. matplotlib caches its font list, so after installing fonts delete `fontlist-*.json` from the directory that `uv run python -c "import matplotlib; print(matplotlib.get_cachedir())"` prints. `uv run python -c "from dse_research_utils.plot.styles import default_font_families; print(default_font_families())"` then lists Noto Sans Math if matplotlib can find it. Without Noto Sans, matplotlib silently sets text in the next installed font in the style's `font.sans-serif` list, such as Arial on Windows. Without Noto Sans Math, it sets mathematics in DejaVu Sans. Graphviz falls back to the system's sans-serif font. Symbols that Noto Sans lacks, such as → and ≤, come from Noto Sans Math and then DejaVu Sans, and matplotlib logs a few `findfont: Failed to find font weight` lines because neither has a medium weight. Those lines are expected.
- **Graphviz** (`brew install graphviz`, `apt install graphviz`, `winget install Graphviz.Graphviz`). The optional model-diagram figure uses `dot`; if it is absent, the fit skips that figure with a warning.
- **[Quarto](https://quarto.org/docs/get-started/)** renders reports. Quarto resolves its Jupyter kernel from `PATH`, independently of the interpreter that ran the fit; see [Full refit](full-refit.md) for what that means in practice.
- **LaTeX** (`quarto install tinytex`) is needed for the report book's `pdf` format. Quarto uses LuaLaTeX by default, and TinyTeX supplies it. HTML loads the fonts from Google Fonts and uses MathML for equations. DOCX readers need the fonts installed. The Quarto post-render script `scripts/restore_docx_math_settings.py` restores the template's math font, which Pandoc drops.

Quarto bundles Pandoc, Dart Sass, Deno and Typst. Run `quarto check` to inspect the installed versions and the resolved LaTeX, Python and Jupyter paths. Confirm that rendering uses this project's Python environment.

### PyTensor compilation on macOS 27

PyTensor 3.3.4 fixed the obsolete `-ld64` linker flag on Apple Clang 21 and later ([pytensor#2432](https://github.com/pymc-devs/pytensor/pull/2432)). PyTensor 3.3.3 needed a compiler wrapper on macOS 27 because the Xcode tools read the flag as a request for a library named `d64`. The locked version compiles with `/usr/bin/clang++` directly.

If you set `PYTENSOR_FLAGS` only to select that wrapper, remove the setting from your shell configuration and unset it in the current shell. If the variable also contains other settings, remove only the wrapper's `cxx` entry. `PYTENSOR_FLAGS` is part of the numerical environment recorded in report and comparison checkpoints, so a changed value prevents reuse of outputs made under the old value.

## Install the documentation tools

Use [fnm](https://github.com/Schniz/fnm) for the Node.js version in `.nvmrc` and install [pnpm](https://pnpm.io/installation). `package.json` pins the pnpm version in `packageManager`; pnpm uses that version in the project, and CI reads the same pin. `pnpm-lock.yaml` records the exact documentation-tool versions and package hashes.

```bash
fnm install
fnm use
pnpm install --frozen-lockfile
pnpm run spellcheck
pnpm run format:check
```

`--frozen-lockfile` fails if the lock does not match `package.json`. After an intentional documentation-tool update, run `pnpm install` and commit `package.json` and `pnpm-lock.yaml` together. `pnpm run format` applies Markdown formatting.

## Refresh the lock after an intentional dependency change

```bash
uv lock
git diff -- uv.lock
```

To take upstream releases within the declared ranges, `uv lock --upgrade` (or `uv lock --upgrade-package <name>` for one). Commit the readable specification and the lockfile together. Do not refresh the lock as an unrelated formatting change: a lock diff is part of the scientific computing change and should be reviewed for unexpected solver upgrades.

Bumping the shared library is a change of the `tag` in `[tool.uv.sources]` followed by `uv lock --upgrade-package dse-research-utils`. Follow the release's upgrade notes in `research/docs/` as well: a raised ceiling can need its packages named explicitly, and a new release can need fonts or other system changes. To develop against a sibling checkout of `research` instead, comment that entry out and use the local-path override noted beside it.

## Relationship to fit manifests

`uv.lock` specifies the environment to install. Each completed fit records the versions it actually used in `fit_manifest.json`. Check both when reproducing or validating a reporting fit.

## CI work selection and compilation reuse

CI always runs lint, type and documentation checks. It skips the model tests and the smoke fit when a change touches only documentation that no test reads, or only the versions of Ruff, ty or the documentation tools in `package.json`. That documentation is the notes, most Markdown guides, bibliographies, diagrams and Quarto settings. Tests read every `.qmd` file, `docs/models/`, the full-refit runbook, the DOCX template and the agent instructions, so changes to those trigger the full checks. So do shared dependencies, `pnpm-lock.yaml`, pnpm workspace settings and unrecognised or unreadable changes. `scripts/ci_changes.py` uses only the Python standard library and does not parse pnpm's YAML files.

The PyTensor cache key records the locked environment except dependencies used exclusively by Ruff and ty. It also records the Python interpreter, runner image, compiler and compilation settings. A source digest lets subsequent runs save newly compiled functions. Restore prefixes include the full environment digest, so a numerical-library change starts a new cache.

## Constraints on a dependency refresh

These apply to the current lock. The [lock history](../../notes/202612231600-environment-lock-history.md) records the refreshes of October to December 2026 and the measurements behind each constraint. Describe a later refresh in its pull request. Add an entry here only for a constraint that the next refresh must keep, and remove it once it no longer applies.

- **JAX and `jaxlib` stay at 0.12.0.1.** `constraint-dependencies` in `pyproject.toml` pins both. On an Apple Silicon Mac, 0.12.1 took [2.62 times as long](../../notes/202612231600-environment-lock-history.md#jax-cpu-sampling-pin-on-18-november-2026) to sample VG01 with the JAX backend. 0.12.2 has not been timed there, so time it before lifting the pin. The shared library's `jax` extra requires a later JAX, so this project declares `jax` and `numpyro` directly. JAX 0.12 needs `AVX2` and `FMA` on x86-64 CPUs.
- **pytest 9.2 needs pytest-xdist 3.9.0 or later.** With an earlier pytest-xdist, pytest 9.2 ignores every `xdist_group` mark and no test fails. `tests/test_xdist_grouping.py` checks the installed pair in the fast set.
- **`environments` names CPython.** Without it, uv also resolves for PyPy, for which the pinned `jaxlib` has no wheels, and `uv lock` fails.
- **Generated databases need DuckDB 2.x.** Rebuild `data/vocabulary.duckdb` with `prepare_data.py` after changing DuckDB's major version.
- **Upstream limits.** PyMC 6.5.1 requires `cachetools<8`, and PyTensor 3.4.1 requires `numba<=0.68.1`. Both `numba` 0.68.1 and `dse-research-utils` 0.20.0 require `numpy<2.6`. The solver applies these limits.

After a refresh, rebuild the data and confirm that the prepared-frame hashes of the registered models match the previous lock; `vocab_growth.analysis_frames` rebuilds the frames without fitting. A new version of PyMC, PyTensor, NumPy, SciPy, pandas, ArviZ, nutpie or `dse-research-utils` changes the executable signature. Fits made before it then fail the signature checks for resume, strict sync and publication.

### Comparing fits made under different locks

- **Tail effective sample size.** ArviZ 1.4, locked on 22 December 2026, measures tail ESS at the 5.5% and 94.5% quantiles. ArviZ 1.3 used the 11% and 89% quantiles. Do not compare `ess_tail`, or a minimum ESS that comes from it, between fits made before and after that change.
- **Draw-by-draw comparisons.** Set `base_compiledir` in `PYTENSOR_FLAGS` to a new directory for each fit. Fits with a shared compile cache have given different draws from fits with an empty one, under the same seed.
