> [!NOTE]
> Drafted by an LLM-based AI tool (Claude Code/Opus 5). Revised with assistance from OpenAI Codex/GPT-6 on 2026-09-17 and Claude Code/Opus 5.6 on 2026-12-23.

# us_03

## Source

Fidler, D.J., Van Deusen, K., Baumer, N.T., Bishop, S.L., & Lanfranchi, S. 
(2026) *English-language MacArthur Bates Communication Development Inventory in
Children with Down syndrome from Project CAPEabilities and Project EXPO*.

## Instrument

The **English CDI Words and Gestures** vocabulary checklist: **396 words**, each
marked by the parent as *understands* or *understands and says or signs*.

## How the source enters the models

The expressive field is a union of spoken and signed words. The source does not separate the two modalities, so the pooled view retains it as `produced` and leaves `spoken` and `signed` missing. A missing signed count does not mean that the child signs no words. The registered models use this source's comprehension observations; they cannot treat its produced count as spoken vocabulary.

Four of the 290 rows are far older than the rest, at 61 to 80 months against 17 to 35, and those children have no second visit. The supplied file has no project identifier and does not confirm that they used the same form, so their 396-word ceiling is uncertain. The loader drops them unless `include_structurally_distinct_subsamples=True`. See `STRUCTURALLY_DISTINCT_SUBSAMPLES` in `vocab_growth.data_utils`.

Three rows record more than 396 words understood (404, 432 and 468), which the form does not allow. The form-ceiling guard in the `vocab_combined` view drops them, with no option to reinstate them. The row with 432 is also one of the four older rows.

The source records no sex. Age is stored in complete months, derived from the supplied fractional month values. See [the data overview](readme.md) and the `us_03` mapping in `vocab_growth.data_utils`.
