# Summary report for parents and practitioners

> [!NOTE]
> Drafted with assistance from Claude Code/Fable 5.1; revised by OpenAI Codex/GPT-6.

> [!WARNING]
> This summary remains unfinished. General guidance is drafted, but the numerical findings, figures, interactive components and site export still need verified output and review.

## What this is

Quarto renders the plain-language companion as individual Markdown pages for planned import into `dsegroup/content` and as a combined DOCX or PDF for editorial review. Fit-derived values come from the report cache via `_summary_data.qmd`.

## Layout

| File                           | Role                                                                                                                      |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------- |
| `_quarto.yml`                  | Project settings for Markdown (`gfm`), execution and output paths.                                                        |
| `_summary_data.qmd`            | Shared helpers for fit-derived values.                                                                                    |
| `<page>.qmd`                   | One standalone page per file. Use the destination folder name as the file stem and an H1 as the title. Omit front matter. |
| `all.qmd`                      | Combined review document with page order, authors and DOCX/PDF settings.                                                  |
| `filters/callouts-to-html.lua` | Converts callouts to the HTML alert blocks the site accepts.                                                              |
| `footer.tex`, `_variables.yml` | PDF draft marker, version and date.                                                                                       |

## Rendering

Run from the repository root. Sync compatible VG20 output to `docs/report/figures/` before reviewing the worked example. A completed signing page will also need VG15 assets. See [the report cache instructions](../runbooks/full-refit.md#3-render-and-compare).

Render Markdown pages to `output/summary/` with the following command. Use the individual page files for review.

```bash
uv run quarto render docs/summary --to gfm
```

Render the combined review document as DOCX or PDF. PDF needs the report fonts and LuaLaTeX.

```bash
uv run quarto render docs/summary/all.qmd --to docx
uv run quarto render docs/summary/all.qmd --to pdf
```

An unqualified project render includes PDF. To preview one page in a browser, render it as HTML.

```bash
uv run quarto render docs/summary/words-understood.qmd --to html
```

## Conventions

- **Numbers come from helpers.** `median_at(age, outcome)`, `interval_at(age, outcome, prob)`, `lower_at` / `upper_at`, `share_below(age, outcome, k)`, `one_in_below(age, outcome, k)`, `n_obs(age, outcome)`, `cap(outcome)`, `years_months(age)` and `generated_from()`. Outcomes are `"understood"` and `"spoken"`; ages are whole months; `k` is one of the pack's bucket thresholds. Most helpers return values with an HTML binding. `years_months` and `cap` return plain text. `share_below` and `one_in_below` read inclusive probabilities, `P(Y <= k)`, so prose must say "k or fewer", not "fewer than k".
- **Component placeholders** are a pair of conditional blocks: `::: {.content-visible when-format="gfm"}` holding the `data-chart-id` div, and `::: {.content-visible unless-format="gfm"}` holding the static figure for DOCX and PDF. The `0.0.0/…` chart identifiers are placeholders until the versioning of the published assets is decided.
- **Callouts** take their title as an attribute (`title="…"`); the Markdown export renders it as a bold first paragraph of the alert block.
- Keep pages self-contained so each export has the context its reader needs. Cross-references between pages resolve only in the combined document.
- Keep the shared helper cell unlabelled to avoid duplicate labels in `all.qmd`. Keep `freeze: false` so edits to the shared include take effect.
- Every page carries the AI-attribution callout the project requires for drafted content; retain it when publishing AI-assisted text.

## Export to the site

The site export script and prediction-pack integration are pending. The chart identifiers and `<span data-vg="…">` bindings reserve places for future components. Use the synced artefacts to verify values and confirm the destination site's import and update behaviour before publication.
