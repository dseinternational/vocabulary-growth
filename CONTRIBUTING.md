# Contributing

> [!NOTE]
> Revised with assistance from OpenAI Codex/GPT-6.

<!-- cspell:words loadgroup -->

We welcome contributions of data, models, code and interpretation. For repository changes, see [checks before opening a pull request](#checks-before-opening-a-pull-request).

## Contributing data

We invite researchers and practitioners to share parent-reported vocabulary checklist data for children with Down syndrome. Sources may include any version of the MacArthur-Bates Communicative Development Inventory (MB-CDI), the DSE Vocabulary Checklists, or another checklist that records whether a child understands, says or signs each word.

For each observation, give the checklist name (for example, MB-CDI Words and Gestures) and the child's age in months when the form was completed or updated. If a child has repeated observations, use the same pseudonymous code for that child throughout.

Include one or more of these totals from the form.

- All words understood, including any the child also speaks or signs
- Words spoken
- Words signed only
- Words both signed and spoken
- All words signed, including any the child also speaks

### Privacy and consent

Share only de-identified data. Remove child and family names, addresses, NHS or medical-record numbers, and dates of birth. Keep any key linking child codes to identities in your own records.

Share data only if you have a lawful basis to do so. By contributing, you confirm you have the consent and/or ethical approval needed for research and open publication. If you are unsure, contact us before sending data.

### Licensing of contributed data

We publish contributed data in this repository under the Creative Commons Attribution 4.0 International (CC BY 4.0) licence. By contributing, you confirm that you hold the rights needed to share the data on those terms. See [data licence](data/LICENSE).

You retain copyright, and others may reuse the data with appropriate credit. We credit the contributing study or researcher in the source documentation and reports. Tell us if you prefer a particular form of attribution.

### How to share data

Contact research@dseinternational.org to agree a secure transfer method before sending any participant data. Do not send participant data as an unencrypted email attachment. We accept spreadsheets, statistical-package files and CSVs and can help prepare them for analysis.

## Contributing code, models and reports

Submit repository changes by pull request. Code uses AGPL-3.0-or-later. Documentation and reports use CC BY 4.0. See the [code licence](LICENSE) and [documentation licence](docs/LICENSE).

For new models, follow the [registration checklist](docs/models/README.md#registering-a-new-model). For report changes, follow the [model report style guide](docs/models/REPORT_STYLE.md). Use British English with one line per prose paragraph and blank lines between paragraphs. The spelling policy is in [.cspell.config.yaml](.cspell.config.yaml).

Identify the AI tool and model near the top of any assisted document, pull request, issue or comment. Preserve earlier attribution. [Attribution examples](AGENTS.md#model-code-and-writing-conventions).

### Checks before opening a pull request

Set up the locked environment and prepare data in a fresh checkout. On Windows PowerShell, set `$env:PYTHONUTF8 = '1'` before running Python. See the [environment guide](docs/runbooks/environment-locks.md) for platform and rendering requirements.

```bash
uv sync --locked
uv run python scripts/prepare_data.py
```

Run the checks relevant to the change. For Python changes, run Ruff, [ty](https://docs.astral.sh/ty/) and the fast tests. ty type-checks the four declaration modules listed under `[tool.ty.src]` in `pyproject.toml`, resolving imports from the locked environment.

```bash
uv run ruff check src/ scripts/ tests/
uv run ty check
uv run pytest
```

The default pytest selection excludes slow tests. Before pushing an engine change, run both sets with `uv run pytest -m "slow or not slow"`. To run the sets in parallel, use these commands separately.

```bash
uv run pytest -n auto --dist loadfile -m "not slow"
uv run pytest -n auto --dist loadgroup -m slow
```

For documentation changes, install the locked tools and run the spelling and formatting checks. Run `pnpm run format` to apply Markdown formatting. After adding or moving a note, run `uv run python tests/test_notes_index.py`.

```bash
pnpm install --frozen-lockfile
pnpm run spellcheck
pnpm run format:check
```

### Commit messages

Use a Conventional Commits subject such as `docs(report): clarify predictive intervals`. Put rationale in the commit body and issue-closing references such as `Closes #123` in the body or pull-request description. [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/).
