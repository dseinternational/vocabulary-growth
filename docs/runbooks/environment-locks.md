# Reproducing the software environment

> [!NOTE]
> Revised with assistance from OpenAI Codex/GPT-6 on 2026-09-17, 2026-10-09, 2026-10-13, 2026-10-21, 2026-10-26, 2026-10-28, 2026-11-03, 2026-11-04, 2026-11-18, 2026-12-02, 2026-12-05, 2026-12-09, 2026-12-12, 2026-12-20 and 2026-12-23, and from Claude Code/Opus 5.5 on 2026-09-27, 2026-09-28, 2026-10-10 and 2026-11-11, and from Claude Code/Opus 5.6 on 2026-12-22.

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
- **LaTeX** (`quarto install tinytex`) is needed for the report book's `pdf` format. Use a XeLaTeX-capable distribution. HTML loads the fonts from Google Fonts and uses MathML for equations. DOCX readers need the fonts installed. The Quarto post-render script `scripts/restore_docx_math_settings.py` restores the template's math font, which Pandoc drops.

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

CI always runs lint, type and documentation checks. It can skip model tests and the smoke fit for ordinary documentation edits or changes limited to Ruff, ty or documentation-tool versions in `package.json`. Shared dependencies, `pnpm-lock.yaml`, pnpm workspace settings, agent instructions, `docs/models/` and unrecognised or unreadable changes trigger the full checks. `scripts/ci_changes.py` uses only the Python standard library and does not parse pnpm's YAML files.

The PyTensor cache key records the locked environment except dependencies used exclusively by Ruff and ty. It also records the Python interpreter, runner image, compiler and compilation settings. A source digest lets subsequent runs save newly compiled functions. Restore prefixes include the full environment digest, so a numerical-library change starts a new cache.

## Dependency change history

### Dependency refresh on 28 October 2026

The shared library is pinned to `v0.19.3`, commit `f881f5830fc68896a888651a08b78898111ba04a`. Its [0.19 upgrade notes](https://github.com/dseinternational/research/blob/v0.19.3/docs/migrating-to-0.19.md) describe dependency and design-token changes since 0.18.0. Version 0.19.3 raises the pandas and Polars minimums to versions already in this project's lock: pandas 3.1.0 and Polars 2.1.0. The lock retains `python-dateutil` 3.0.0 and JAX/`jaxlib` 0.12.0.1. JAX 0.12 requires `AVX2` and `FMA` on x86-64 CPUs; the patch fixes Windows CPU intrinsics. DuckDB remains at 2.0.0, whose generated database files require DuckDB 2.x.

The refresh advances pytest to 9.2.0, Ruff to 0.17.3 and the Hatchling build minimum to 1.33.0, together with compatible indirect Python dependencies. PyTensor 3.3.4 requires Numba at most 0.68.0, and PyMC 6.3.2 requires `cachetools` below 7, so newer releases of those two packages cannot enter this environment. The documentation packages, pnpm and GitHub Actions were already current when checked.

The categorical colour order is blue, orange, green, purple, teal and pink. The project's role-based indices stay the same: words understood, spoken and signed use indices 0, 1 and 2; Down syndrome, typically developing and their difference use 0, 2 and 1. In these role mappings, orange represents speech and differences, and green represents signing and typically developing references. Historical fit manifests retain their original environment and remain subject to the fit-compatibility checks.

### Dependency refresh on 3 November 2026

The shared library remains at `v0.19.3`. The lock advances PyMC from 6.3.2 to 6.4.0, PyTensor from 3.3.4 to 3.3.7 and PyArrow from 26.0.0 to 26.0.1. [PyMC 6.4.0](https://github.com/pymc-devs/pymc/releases/tag/v6.4.0) adds `better-optimize` for `find_MAP` and fixes LKJ forward sampling and log-density normalisation. This project does not call `find_MAP`, but it does use LKJ covariance priors. Existing fit-compatibility checks still apply; this refresh does not certify samples made with older numerical libraries. PyTensor still requires Numba at most 0.68.0, and PyMC still requires `cachetools` below 7, so those packages remain at 0.68.0 and 6.2.6.

The [LKJ correction](https://github.com/pymc-devs/pymc/pull/8497) changes the saved log probabilities for VG24 and VG25. Their three-dimensional LKJ prior has concentration 2. The normalising constant makes the prior density integrate to one; its correct logarithm is $-\log(3\pi^2/16)$, whereas the old implementation used the opposite sign. The resulting change is about $-1.2309666763$ at every parameter point. Both saved points for each model agree with this change within $4\times10^{-9}$. Only those log probabilities were regenerated; the saved parameters, graph structures and coordinates remain unchanged. This constant correction does not change the posterior shape with fixed concentration, although the separate forward-sampling correction changes prior draws.

The correlation-prior test evaluates the fitted density at 72 fixed combinations of correlation matrices, variable orderings and scales. It converts the density on Cholesky factors to a density on correlations and scales, then divides out the independent HalfNormal scale densities. The result must agree with the normalised LKJ(2) density $16\det(R)/(3\pi^2)$ for every case. This checks the density shape, normalisation and symmetry under all six variable orderings. The separate scale-prior sampling test remains. Model and fit sampling settings are unchanged.

The direct development minimums advance to IPython 9.18.1 and mypy 2.4.1. Compatible indirect packages also advance, including `python-dateutil` 4.0.0 and Soup Sieve 4.0. The [`python-dateutil` release](https://dateutil.readthedocs.io/en/stable/changelog.html#version-4-0-0-2026-11-01) drops Python versions older than 3.11 and rejects malformed numeric fields in ISO dates. [Soup Sieve 4.0](https://facelessuser.github.io/soupsieve/about/changelog/#40) changes CSS selection inside HTML templates and iframes. The project uses Python 3.14 and has no direct calls to either package.

The direct documentation packages remain unchanged. Their lock refresh updates `ansi-regex` to 6.5.0, `fast-equals` to 6.2.2 and `semver` to 7.8.6. pnpm advances from 12.15.0 to [12.16.1](https://github.com/pnpm/pnpm/releases/tag/v12.16.1), with matching package-manager entries in `pnpm-lock.yaml`. CI advances `pnpm/action-setup` to [6.1.1](https://github.com/pnpm/action-setup/releases/tag/v6.1.1) and `astral-sh/setup-uv` to [10.3.3](https://github.com/astral-sh/setup-uv/releases/tag/v10.3.3). The other GitHub Actions and the Hatchling build minimum were current when checked.

### Dependency refresh on 11 November 2026

The shared library is pinned to `v0.19.4`, commit `bd916566081579e19031cabb637475a26cbd62aa`. Its [0.19.4 upgrade notes](https://github.com/dseinternational/research/blob/v0.19.4/docs/migrating-to-0.19.md) raise eight minimums, including PyMC to 6.4.0, PyTensor to 3.3.7, PyArrow to 26.0.1, h5netcdf to 1.8.2 and pandas to 3.1.1. Only the pandas minimum is above the previous lock. The release changes no library code apart from its version string. Its design-token pin advances, but the research colour file and the figure colours are unchanged.

The lock advances PyTensor from 3.3.7 to [3.3.8](https://github.com/pymc-devs/pytensor/releases/tag/rel-3.3.8) and pandas from 3.1.0 to [3.1.1](https://pandas.pydata.org/docs/whatsnew/v3.1.1.html). PyTensor 3.3.8 speeds up Numba compilation and corrects Numba sampling from the unweighted `choice` operation. The model graphs do not use that operation; the project draws subsets with NumPy's generator outside the graph. Pandas 3.1.1 stops missing datetime values becoming Unix-epoch timestamps when converted to Arrow timestamp types, and corrects data sharing after Arrow-backed forward and backward fill. PyTensor 3.3.8 still requires Numba at most 0.68.0, and PyMC 6.4.0 still requires `cachetools` below 7, so those packages remain at 0.68.0 and 6.2.6 although Numba 0.68.1 and `cachetools` 8.0.0 are available.

PyTensor, pandas and `dse-research-utils` are among the numerical packages in the executable signature. Fits made before this refresh therefore fail the signature checks for resume, strict sync and publication under the new lock. This refresh does not certify their samples; the existing fit-compatibility rules apply.

The lint minimum and lock advance Ruff from 0.17.3 to 0.17.4. Compatible indirect packages also advance, including `filelock` 4.2.10, JupyterLab 4.6.6, Notebook 7.6.5, `markdown-it-py` 4.3.0, `mdit-py-plugins` 0.7.0, `platformdirs` 4.14.5, `pyzmq` 27.3.0, Soup Sieve 4.1, `threadpoolctl` 3.8.0 and Tornado 6.6.1.

CSpell advances from 10.4.0 to [10.4.1](https://github.com/streetsidesoftware/cspell/releases/tag/v10.4.1), with its bundled dictionaries, `ansi-regex` 6.6.0 and `commander` 15.1.0. pnpm advances from 12.16.1 to [12.18.0](https://github.com/pnpm/pnpm/releases/tag/v12.18.0), with matching package-manager entries in `pnpm-lock.yaml`; 12.19.0 is on pnpm's `next-12` channel. The GitHub Actions, Hatchling build minimum and other direct development minimums were current when checked.

Three releases published on 11 November, a few hours before this check, are held at their previous versions: h5netcdf 1.8.3, which writes the traces; `jsonpointer` 3.12; and Prettier 3.10.0. The next refresh can take them once they have been available for a few days. `uv lock --upgrade` and `pnpm update` do not retain this hold.

### pytest held below 9.2 on 11 November 2026

The development requirement is now `pytest>=9.1.1,<9.2`, and the lock returns pytest from 9.2.0 to 9.1.1. No other package changes. pytest 9.2.0 derives each test's node ID from a structured `Node._id`. pytest-xdist 3.8.0, still the latest release, marks `xdist_group` tests under `--dist loadgroup` by writing the older `item._nodeid` attribute, which pytest 9.2 no longer reads ([pytest-xdist#1386](https://github.com/pytest-dev/pytest-xdist/issues/1386)). With that pair, every group mark was ignored and no test failed. Each slow module that shares a module fixture under a group mark set the fixture up again on several workers. `test_graph_equivalence.py` rebuilt every registered graph on each of those workers. `test_observation_deterministics.py` ran its two VG07 fits on four or five workers, and their concurrent compilation exposed the cache-dependent result fixed in [#406](https://github.com/dseinternational/vocabulary-growth/pull/406).

A `conftest.py` hook that copied the group suffix into `Node._id` would keep pytest 9.2. It would depend on private attributes of both packages, however, and the upstream fix ([pytest-xdist#1388](https://github.com/pytest-dev/pytest-xdist/pull/1388), merged but unreleased) sends group names to the scheduler separately instead. The version cap uses only published package versions. Lift it when a pytest-xdist release includes that fix, and raise the `pytest-xdist` minimum to that release in the same change.

`tests/test_xdist_grouping.py` runs a small grouped suite on two workers under `--dist loadgroup` and fails if a group runs on more than one worker. It runs in the fast set. A lift without the pytest-xdist fix, or any later dependency change with the same effect, therefore fails CI.

### Dependency refresh on 18 November 2026

The Python lock advances 16 packages. NumPy 2.5.5 fixes bugs in array operations. The new NumPy version changes the executable signature used to check fit compatibility for resume, strict sync and publication. JAX and its compiled library advance to 0.12.1. They change how the CPU computes logarithms, which can change rounding in fits that use the JAX backend. The lock also takes h5netcdf 1.8.3, which fixes reading scalar HDF5 reference attributes, and raises the Ruff minimum to 0.17.5. [NumPy release notes](https://github.com/numpy/numpy/releases/tag/v2.5.5), [JAX release notes](https://github.com/jax-ml/jax/releases/tag/jax-v0.12.1), [h5netcdf release notes](https://github.com/h5netcdf/h5netcdf/releases/tag/v1.8.3).

PyMC requires `cachetools<7` and PyTensor requires `numba<=0.68.0`. pytest remains at 9.1.1 because the grouping fix has yet to ship in a pytest-xdist release. The shared library tag, Hatchling minimum and GitHub Actions were current when checked.

The documentation tools advance to CSpell 10.5.1, Prettier 3.10.1 and pnpm 12.21.0. CSpell 10.5.2 and `fast-equals` 6.3.0 were younger than pnpm's default one-day release age at resolution time. [CSpell release notes](https://github.com/streetsidesoftware/cspell/releases/tag/v10.5.1), [Prettier release notes](https://github.com/prettier/prettier/releases/tag/3.10.1), [pnpm release notes](https://github.com/pnpm/pnpm/releases/tag/v12.21.0).

### JAX CPU sampling pin on 18 November 2026

The project pins JAX and `jaxlib` to 0.12.0.1 in uv's `constraint-dependencies`. On an Apple Silicon Mac, updating that pair alone increased VG01's posterior sampling time from 60.8 to 159.4 seconds, or 2.62 times as long. Updating NumPy alone took 61.4 seconds. The pin retains NumPy 2.5.5 and the other updates from the refresh above.

Each row is one sequential fit using the same model code and input data. All four used the JAX backend, the `test` configuration and seed 47. Each fit used four chains, with 2,000 warm-up iterations and 2,000 retained draws per chain.

| Environment              | JAX and `jaxlib` | NumPy | Posterior sampling | Max R-hat | Min effective sample size |
| ------------------------ | ---------------- | ----- | -----------------: | --------: | ------------------------: |
| Previous lock            | 0.12.0.1         | 2.5.4 |             60.8 s |    1.0031 |                     995.5 |
| NumPy only               | 0.12.0.1         | 2.5.5 |             61.4 s |    1.0031 |                     995.5 |
| JAX and `jaxlib` only    | 0.12.1           | 2.5.4 |            159.4 s |    1.0041 |                     989.3 |
| Full 18 November refresh | 0.12.1           | 2.5.5 |            159.7 s |    1.0041 |                     989.3 |

All four fits passed the convergence checks and recorded zero divergences. The NumPy-only fit reproduced the previous lock's sampled parameter draws bit for bit, and the JAX-only fit reproduced the fully updated lock's draws. The comparison measures the effect of updating JAX and `jaxlib` together on this CPU and model.

### Type checker change on 2 December 2026

[ty](https://docs.astral.sh/ty/) 1.0.0 replaces mypy 2.4.1 in the `typecheck` group. The lock removes mypy and its four exclusive dependencies and adds ty, which has none. No runtime package changes, and the compiled-cache environment digest is unchanged. ty resolves third-party types from the installed packages, so its CI job installs the locked environment rather than the tool alone. See [the implementation record](../../notes/202612021536-ty-type-checking.md).

### Dependency refresh on 2 December 2026

The Python lock updates 22 packages, including pandas 3.1.2, Polars 2.2.0 and DuckDB 2.0.1. The pandas version changes the executable signature used for fit validation. On Windows x86-64, the regenerated vocabulary CSV and the prepared-frame hashes of all 23 registered models match the previous lock. The Ruff and IPython minimums advance to 0.17.6 and 9.19.1. [pandas release notes](https://pandas.pydata.org/docs/whatsnew/v3.1.2.html), [Polars release notes](https://github.com/pola-rs/polars/releases/tag/py-2.2.0), [DuckDB release notes](https://github.com/duckdb/duckdb/releases/tag/v2.0.1).

JAX retains the CPU sampling pin described above, and pytest stays below 9.2 while the grouping fix awaits a pytest-xdist release. PyMC 6.4 limits PyTensor to versions below 3.4 and `cachetools` to versions below 7. PyTensor 3.3.8 limits Numba to 0.68.0 or earlier. The Microsoft Authentication Library limits `cryptography` to versions below 51.

The documentation tools advance to Node.js 26.14.0, pnpm 12.25.1 and CSpell 10.6.0. CSpell 10.7.0 and `fast-equals` 6.4.3 were younger than pnpm's default one-day release age. CI advances `actions/setup-node` to v7.2.0 and `astral-sh/setup-uv` to v10.4.1. [Node.js release notes](https://nodejs.org/en/blog/release/v26.14.0), [pnpm release notes](https://github.com/pnpm/pnpm/releases/tag/v12.25.1), [CSpell release notes](https://github.com/streetsidesoftware/cspell/releases/tag/v10.6.0).

### Dependency refresh on 5 December 2026

The Python lock advances ten packages, including xarray 2026.12.0, Tornado 6.6.2 and ty 1.2.0. xarray drops support for Python 3.11. The workflow records the xarray version in its checkpoint fingerprint, so it rebuilds outputs whose checkpoints contain the previous version. Tornado fixes several security issues. The ty minimum advances to match the lock. On Apple Silicon, the regenerated vocabulary CSV and the prepared-frame hashes for all 23 registered models match the previous lock. [xarray release notes](https://docs.xarray.dev/en/stable/whats-new.html#v2026-12-0-dec-3-2026), [Tornado release notes](https://www.tornadoweb.org/en/stable/releases/v6.6.2.html), [ty release notes](https://github.com/astral-sh/ty/releases/tag/1.2.0).

The JAX and pytest pins stay in place. PyMC's dependency ranges keep PyTensor at 3.3.8 and `cachetools` at 6.2.6. PyTensor caps Numba at 0.68.0, and the Microsoft Authentication Library caps `cryptography` below 51.

The documentation tools advance to CSpell 10.7.0, Prettier 3.10.2 and pnpm 12.26.0. CI advances `astral-sh/setup-uv` to v10.4.2. [CSpell release notes](https://github.com/streetsidesoftware/cspell/releases/tag/v10.7.0), [Prettier release notes](https://github.com/prettier/prettier/releases/tag/3.10.2), [pnpm release notes](https://github.com/pnpm/pnpm/releases/tag/v12.26.0), [setup-uv release notes](https://github.com/astral-sh/setup-uv/releases/tag/v10.4.2).

### Dependency refresh on 9 December 2026

The Python lock advances eight packages, including `filelock` to 4.4.1 and ty to 1.3.0. The ty minimum advances to match the lock. On Apple Silicon, the regenerated vocabulary CSV and the prepared-frame hashes for all 23 registered models match the previous lock. The JAX sampling and pytest grouping constraints still apply. [ty release notes](https://github.com/astral-sh/ty/releases/tag/1.3.0), [pytest-xdist release tracker](https://github.com/pytest-dev/pytest-xdist/issues/1407).

The documentation toolchain advances pnpm to 12.28.0 and the indirect dependency `flatted` to 3.6.1. pnpm fixes a crash when reading deeply nested JSON. [pnpm release notes](https://github.com/pnpm/pnpm/releases/tag/v12.28.0).

### Dependency refresh on 12 December 2026

The Python lock updates 18 packages. [`dse-research-utils` 0.19.5](https://github.com/dseinternational/research/blob/v0.19.5/docs/migrating-to-0.19.md) resolves to commit `0fe01c3ed15ff543db2c3ee9aae9e472ed6e04b8`. The lock includes [PyMC 6.5.0](https://github.com/pymc-devs/pymc/releases/tag/v6.5.0), PyTensor 3.4.1, Numba 0.68.1 and `scikit-learn` 1.10.0. PyMC requires `cachetools<8`, so the lock uses 7.3.6.

On Apple Silicon, the regenerated vocabulary CSV and the prepared data for all 23 registered models have the same hashes as before. PyMC, PyTensor and `dse-research-utils` change the executable signature. Fits made with the previous lock therefore fail the signature checks for resume, strict sync and publication.

The shared library's [`jax` extra](https://github.com/dseinternational/research/blob/v0.19.5/src/python/pyproject.toml) now requires JAX 0.12.1 or later. This project declares `jax` and `numpyro` directly to retain the 18 November pin on JAX and `jaxlib`. The lock keeps `numpyro` at 0.22.0.

The VG01 check on Apple Silicon compared the two JAX pairs with all other package versions held fixed. Both fits used the `test` configuration, the JAX backend and seed 47. Posterior sampling took 159.0 seconds with 0.12.1 and recorded 16 divergences. With 0.12.0.1 it took 73.9 seconds and recorded none. Only the latter passed the convergence checks. The 0.12.0.1 run overlapped a separate Numba fit, so the timings give an approximate comparison. One seed cannot establish how often divergences occur.

[pytest-xdist 3.9.0](https://github.com/pytest-dev/pytest-xdist/blob/v3.9.0/CHANGELOG.rst) fixes the grouping problem described on 11 November. With pytest 9.2.0, the two-worker test confirmed that all tests in a group ran on one worker. The development minimums also advance to Ruff 0.17.7 and ty 1.4.0.

The documentation tools advance to [Node.js 26.15.0](https://nodejs.org/en/blog/release/v26.15.0) and [pnpm 12.29.0](https://github.com/pnpm/pnpm/releases/tag/v12.29.0). The lock updates the indirect dependency `fast-equals` to 6.4.4.

### Dependency refresh on 20 December 2026

The shared library advances to `v0.19.6` at `e2eb0a1d0134b4f42c01317c4ea709e209197fc0`. The lock takes PyMC 6.5.1 and h5netcdf 1.9.0. PyMC removes the `drop_first` argument from `pm.gp.HSGP` and corrects some float32 calculations. This project calls `pm.gp.HSGP` without that argument. h5netcdf now caches variable and dimension metadata. [Shared library upgrade notes](https://github.com/dseinternational/research/blob/v0.19.6/docs/migrating-to-0.19.md).

On Windows x86-64, the regenerated vocabulary CSV and all 23 prepared-frame hashes match the previous lock. PyMC and `dse-research-utils` change the executable signature used for resume, strict sync and publication. The JAX CPU sampling pin still applies, and PyMC requires `cachetools<8`.

The development minimums advance to Ruff 0.17.8 and ty 1.5.0. JupyterLab 4.7.0 moves its extension manager to `httpx2`, which replaces `httpx` and `httpcore` in the lock with `httpx2` and `httpcore2`. [JupyterLab release notes](https://github.com/jupyterlab/jupyterlab/releases/tag/v4.7.0).

The documentation tools advance to Node.js 26.15.1, pnpm 12.30.1, the Italian spelling dictionary 3.1.8 and Prettier 3.10.3. The lock also refreshes bundled CSpell dictionaries and other indirect packages. [Node.js release notes](https://nodejs.org/en/blog/release/v26.15.1), [pnpm release notes](https://github.com/pnpm/pnpm/releases/tag/v12.30.1), [Prettier release notes](https://github.com/prettier/prettier/releases/tag/3.10.3).

### Dependency refresh on 22 December 2026

The Python lock advances seven packages: ArviZ 1.4.0 with its three component packages, PyArrow 27.0.0, `pyreadstat` 1.3.9 and `numpyro` 0.23.0. On Windows x86-64, the regenerated vocabulary CSV and all 23 prepared-frame hashes match the previous lock. ArviZ changes the executable signature used for resume, strict sync and publication. [ArviZ release notes](https://github.com/arviz-devs/arviz/releases/tag/v1.4.0), [arviz-stats release notes](https://github.com/arviz-devs/arviz-stats/releases/tag/v1.4.0), [Arrow release notes](https://arrow.apache.org/release/27.0.0.html), [`numpyro` release notes](https://github.com/pyro-ppl/numpyro/releases/tag/0.23.0).

ArviZ 1.4 changes the tail effective sample size (ESS), which counts towards the convergence gate's minimum of 400. `az.summary` now measures it at the 5.5% and 94.5% quantiles, the ends of the 89% interval that the reports use. ArviZ 1.3 measured it at the 11% and 89% quantiles. In 80 simulated sets of six autocorrelated normal chains with 6,000 draws each, the new value was between 0.998 and 1.265 times the old one, with a median ratio of 1.114. Real posteriors can differ in either direction. Do not compare `ess_tail`, or a minimum ESS that comes from it, between fits made before and after this refresh. In a comparison on simulated data, bulk ESS, R-hat, highest-density intervals and leave-one-out scores were unchanged.

ArviZ 1.4 also changes how `az.loo` treats a row whose log likelihood is the same in every draw, such as a spoken count given no understood words. It now warns and returns a missing Pareto k where 1.3 raised an error. The fit pipeline still drops these rows, so its leave-one-out summaries are unaffected. `scripts/loo_compare.py` does not drop them. It previously skipped such an outcome and now scores it, counting those rows in `pareto_k_nonfinite` and `pareto_k_unusable`. `az.from_dict` no longer adds chain and draw coordinates to xarray inputs, so the trace-plot tests now supply them.

On Windows x86-64, a VG01 `dev` fit with seed 47 produced bit-identical posterior draws under both locks when each used an empty PyTensor compile cache. Earlier fits with the old lock and the shared cache reproduced each other but gave different draws from these. When comparing fits draw by draw, set `base_compiledir` in `PYTENSOR_FLAGS` to a new directory for each one.

The shared library advances to `v0.19.7` at `5bb1992a43a43cf7ea8a7f411f0cffb42e7c7fde` in a second change on the same day. It raises its minimums to versions already in this lock, and its code differs from `v0.19.6` only in the version number. No other package moves. The new version changes the executable signature again. The shared `jax` extra now requires JAX 0.12.2 or later, so this project still declares `jax` and `numpyro` directly. [Shared library upgrade notes](https://github.com/dseinternational/research/blob/v0.19.7/docs/migrating-to-0.19.md).

The `environments` list in `pyproject.toml` now names CPython. Without it, uv also resolved for PyPy on Python 3.15, for which the pinned `jaxlib` has no wheels, and `uv lock` failed for any change to the dependencies. The locked packages for the four supported platforms are the same.

JAX 0.12.2 is available. The CPU sampling pin stays because the slowdown that prompted it was measured on Apple Silicon and 0.12.2 has not been timed there. PyMC requires `cachetools<8`. The documentation tools, Node.js 26.15.1, the GitHub Actions and the Hatchling and development minimums were current when checked.

### Dependency refresh on 23 December 2026

<!-- cspell:words jsonpointer Pygments -->

The Python lock advances `jsonpointer` to 3.13 and Pygments to 2.21.1. The Pygments release fixes cases where highlighting took too long or failed to finish. [jsonpointer release](https://pypi.org/project/jsonpointer/3.13/), [Pygments release notes](https://pygments.org/docs/changelog/#version-2-21-1).

The JAX and `jaxlib` CPU sampling pin remains at 0.12.0.1. PyMC 6.5.1 still requires `cachetools<8`. The shared library, Hatchling, Node.js, pnpm, documentation packages and GitHub Actions had no compatible updates when checked.

On Apple Silicon with Python 3.14.11, the regenerated vocabulary CSV, prepared-frame hashes for all 23 registered models and executable signature match the previous lock.
