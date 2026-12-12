# Vocabulary growth in children with Down syndrome

> [!NOTE]
> Revised with assistance from OpenAI Codex/GPT-6.

> [!WARNING]
> This study is in progress. Models and findings are preliminary.

This study uses parent-reported checklist data from several countries to estimate how many words children with Down syndrome understand, speak and sign at different ages and how much those counts vary between children.

The aim is to give families, teachers and practitioners evidence to help interpret vocabulary development. The estimates describe groups of children. They do not set targets for an individual child or show which teaching methods cause better outcomes.

## Study approach

The Bayesian models estimate age trajectories, growth rates and the spread of counts among children of the same age. They express uncertainty as probability distributions and account for differences between studies and children. Joint models describe the shares of understood vocabulary that children speak or sign.

The typically developing comparison data come from Wordbank. The models express counts on a common 810-word reference scale, an assumption that matters because source checklists have different items and ceilings. Limited follow-up constrains what the study can say about change within a child.

## Reading the project

| Start here                                                   | Purpose                                                                        |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------ |
| [Technical report](docs/report/index.qmd)                    | Methods and report chapters; some findings chapters are unfinished.            |
| [Reporting plan](docs/models/reporting-plan.md)              | Which models answer the study questions and how we document their development. |
| [Plain-language summary](docs/summary/README.md)             | Unfinished outline for families and practitioners.                             |
| [Model inventory](docs/models/README.md)                     | Model structures, reporting roles and links to individual reports.             |
| [Data guide](data/readme.md)                                 | Sources, variables and preparation.                                            |
| [Notes index](notes/README.md)                               | Dated analyses, decisions and run records.                                     |
| [Code walkthrough](docs/tutorials/model-code-walkthrough.md) | A worked introduction to the model code.                                       |

Read numerical results with their fit date, model definition and caveats. Older notes can explain a decision without describing the current data or fit.

## Getting started

Install `uv`, then clone the repository and prepare the data. On Windows PowerShell, set `$env:PYTHONUTF8 = '1'` before running Python.

```bash
git clone https://github.com/dseinternational/vocabulary-growth.git
cd vocabulary-growth
uv sync --locked
uv run python scripts/prepare_data.py
```

To check that fitting works, run a short development fit.

```bash
uv run python scripts/fit_model.py vg01 --config dev
```

For supported platforms and report tools including Quarto, Graphviz and the PDF fonts, see the [environment guide](docs/runbooks/environment-locks.md). For a reporting-quality run, follow the [full-refit runbook](docs/runbooks/full-refit.md).

## Contributing

Read the [contribution guide](CONTRIBUTING.md) for local checks and how to share participant data securely. The [agent instructions](AGENTS.md) cover repository-specific model, data and publication rules.

## Licences

- Source code uses GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later). See [LICENSE](LICENSE) and the source headers.
- Documentation, reports and papers use Creative Commons Attribution 4.0 International (CC BY 4.0). See [docs/LICENSE](docs/LICENSE).
- Data use CC BY 4.0. See [data/LICENSE](data/LICENSE) and the source records.
