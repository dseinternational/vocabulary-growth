> [!NOTE]
> Drafted or revised with assistance from Claude Code/Opus 5.5.

# Type checking with ty

> [!IMPORTANT]
> Implementation record, 2026-12-02. [ty](https://docs.astral.sh/ty/) 1.0.0, released on 1 December 2026, replaces mypy 2.4.1 as the project's type checker. The checked scope is unchanged. Measured on Windows 11 AMD64 with Python 3.14 and the locked environment at `a168cca`.

## 1. What changed

The `typecheck` dependency group holds `ty>=1.0.0` instead of mypy. Locking removed mypy, `mypy-extensions`, `librt`, `pathspec` and `ast-serialize` and added ty, which has no dependencies. No runtime package moved, so the compiled-cache environment digest from `scripts/ci_changes.py` is unchanged and existing PyTensor caches remain valid.

`[tool.ty]` in `pyproject.toml` replaces `[tool.mypy]`. It checks the same four declaration modules: `analysis_frames.py`, `models/catalogue.py`, `models/definitions.py` and `models/subject_effects.py`. The graph code stays outside the scope for the reason given in [the catalogue note](202608311230-model-catalogue.md). ty follows first-party imports for their types but reports only on the included files, as mypy's `follow_imports = "silent"` did. Run it with `uv run ty check`.

`python-platform = "all"` checks against every supported platform rather than the host's. On this revision `all`, `linux` and `win32` produced identical results, so the setting removes a possible source of disagreement between Windows and the Linux runner without changing today's output.

`.github/lsp.json` now starts `uv run --no-sync ty server` instead of Pyright's language server. Editors and coding agents that read it therefore use the locked ty version and the same `[tool.ty]` scope as CI. `--no-sync` stops the server from changing the environment when it starts, which matters while a fit is running; run `uv sync --locked` first. In a stdio handshake the server reported an `invalid-assignment` probe in an unsaved copy of `subject_effects.py` and nothing in `report_cells.py`, which is outside the scope, as `ty check` does.

## 2. Why the CI job installs the locked environment

mypy ran in the `lint` job with only its own group installed, and `ignore_missing_imports` turned the scientific stack into `Any`. Locally, pandas behaved the same way because it ships no `py.typed` marker. ty instead reads installed package source whether or not the package declares types. The two environments therefore give different answers:

| Environment            | Four declaration modules                                          |
| ---------------------- | ----------------------------------------------------------------- |
| `typecheck` group only | `import-not-found` for numpy and pandas in `analysis_frames.py`   |
| Locked environment     | One `not-callable` finding in `analysis_frames.py`; see section 3 |

Suppressing unresolved imports in CI would hide what a local run reports. The new `typecheck` CI job runs `uv sync --locked` before `uv run --no-sync ty check`, so CI and local runs resolve the same packages. It is separate from `lint`, so Ruff does not wait for the sync, and it is not gated by the `changes` job. `scripts/ci_changes.py` now treats Ruff and ty as the tool-only dependencies. A ty version bump alone still skips the model tests, and `tests/test_ci_changes.py` checks this against the real `pyproject.toml` and `uv.lock`.

## 3. The one finding in scope

`analysis_frame_hash` calls `pd.util.hash_pandas_object`. pandas provides that public function through a module-level `__getattr__` annotated as returning `object`, so ty reports the call as `not-callable`. The code is correct. The line carries `# ty: ignore[not-callable]` with a comment explaining why.

Comments and docstrings are outside the executable signature (`models/implementation_identity.py`). The per-module source hashes for all 94 package modules were identical before and after this change, so no fit is made stale. The same applies to the three docstring and comment references to mypy in `definitions.py` that now name ty.

A probe assignment of a string to an `int` in each of the three other modules was reported in all three, which confirms that the included files are checked.

## 4. Outside the scope

Run over whole directories against the locked environment, ty 1.0.0 reports:

| Directory    | Diagnostics | Most frequent rules                                                               |
| ------------ | ----------: | --------------------------------------------------------------------------------- |
| `src/`       |         129 | `not-subscriptable` 41, `missing-union-attribute` 38, `invalid-argument-type` 32  |
| `scripts/`   |         125 | `invalid-argument-type` 40, `missing-union-attribute` 37, `missing-attribute` 14  |
| `tests/`     |         322 | `invalid-argument-type` 172, `missing-union-attribute` 86, `not-subscriptable` 23 |
| `examples/`  |           0 |                                                                                   |
| `notebooks/` |           0 |                                                                                   |

In `src/` most findings fall into three groups. `Optional` values are not narrowed where the code relies on an invariant established elsewhere, such as report frames that are `None` only on paths that return early. PyTensor's `SharedVariable` has no `__getitem__` in its annotations. pandas labels are `Hashable` where the code passes them to `int`, `sorted` or `str` parameters. Seven spot-checked findings in three places were guarded at runtime by `getattr`, the `use_sign_cross_lag` switch read through `getattr`, or the `nested` flag that accompanies the optional `q_name`. They were narrowing gaps, not bugs. In `recovery/resume.py`, a dictionary is stored in a mapping that `file_hashes` annotates as `dict[str, str]`; that annotation is narrower than its use. The remaining findings were not individually reviewed.

Broadening the scope within `src/vocab_growth` needs code changes such as `assert`, `cast` or narrower annotations. Each one changes the executable signature and stales every fit unless the change is recorded with `resume_from_trace.py --allow-implementation-change`. That work therefore belongs with a planned refit or a reviewed implementation-change record. `scripts/` and `tests/` are outside the signature, but many of their findings come from types declared in `src/`. ty's `--add-ignore` option and its diagnostic baselines, which are still in preview, can record existing findings while new code is checked.

## 5. Checks

`uv run ty check` passes. `uv run ruff check src/ scripts/ tests/` passes. `tests/test_ci_changes.py` passes, including the new checks that every tool in `TOOLS` is in the real lock and that a ty version bump in the real `pyproject.toml` is classified as tool-only. This change itself is classified as needing the full checks, because the type-checker group and its configuration both changed.
