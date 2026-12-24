# Data

> [!NOTE]
> Revised with assistance from OpenAI Codex/GPT-6 and Claude Code/Opus 5.6.

Run `uv run python scripts/prepare_data.py` to rebuild `data/vocab_data_merged.csv` and `data/vocabulary.duckdb`. The source records describe the original checklists and preparation. The model loaders in `vocab_growth.data_utils` apply model-specific exclusions.

- [`ie_01`: Ireland 01](vocab_data_ie_01.md)
- [`ie_02`: Ireland 02](vocab_data_ie_02.md)
- [`it_01`: Italy](vocab_data_it_01.md)
- [`nz_01`: New Zealand](vocab_data_nz_01.md)
- [`es_01`: Spain](vocab_data_es_01.md)
- [Wordbank](wordbank_administration_data.md)
- [`uk_01`: UK 01](vocab_data_uk_01.md)
- [`uk_02`: UK 02](vocab_data_uk_02.md)
- [`uk_03`: UK 03](vocab_data_uk_03.md)
- [`uk_04`: UK 04](vocab_data_uk_04.md)
- [`uk_05`: UK 05](vocab_data_uk_05.md)
- [`uk_06`: UK 06](vocab_data_uk_06.md)
- [`uk_07`: UK 07](vocab_data_uk_07.md)
- [`us_01`: US 01](vocab_data_us_01.md)
- [`us_02`: US 02](vocab_data_us_02.md)
- [`us_03`: US 03](vocab_data_us_03.md)

Published sample sizes and scores from other Down syndrome checklist studies are in a separate [literature record](literature/laudanska_2026_cdi_ds_table_s2.md). Data preparation and the models do not use it.

## Measures and model restrictions

The models express counts on a common 810-word reference scale. Preparation retains each form's own ceiling because the checklists cover different words. A count near a short form's ceiling describes vocabulary covered by that form.

Run `uv run python scripts/data_coverage.py` after preparing the database to see which Down syndrome studies contribute understood and spoken counts in each six-month age band. Its `ceiling_by_form.csv` table counts observations at or above 90% of each form's own ceiling before model exclusions. The script writes its tables and heatmaps to `<output-root>/data/`.

Speech and signing can overlap. Use the recorded union or a valid cross-tabulation for distinct expressive vocabulary, rather than adding their marginal totals. Some sources record sign-only words; others record total signs or symbolic gestures. Their source notes explain which field can enter a signing model.

Read the [model inventory](../docs/models/README.md) for age, language and outcome restrictions. Read the relevant constant's docstring in [data_utils.py](../src/vocab_growth/data_utils.py) before changing an exclusion.

## Age

The harmonised `age` field records complete months. Preparation uses the finest age each source supplies and rounds any fractional month down. See the [DSE decision of 15 September 2026](https://github.com/dsegroup/research-data-analysis/pull/23).

| Source age | Sources |
| --- | --- |
| Months and days | `es_01`, `uk_03`, `uk_04` |
| Days | `uk_05` |
| Fractional months | `us_03` |
| Complete months | `uk_07` (chronological age) |
| Integer months | `us_01` (built by `scripts/build_us01_source.py`), Wordbank |
| Whole months as supplied, rounding method unknown | `ie_01`, `ie_02`, `it_01`, `nz_01`, `uk_01`, `uk_02`, `uk_06`, `us_02` |

## License

The data use the Creative Commons Attribution 4.0 International (CC BY 4.0) licence. See [licence terms](LICENSE).
