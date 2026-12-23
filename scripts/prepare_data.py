# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

# run from repository root with `python scripts/prepare_data.py`

import os
import time

import duckdb
import pandas as pd

from vocab_growth.data_utils import (
    drop_ie02_withheld_administrations,
    drop_ie02_withheld_subjects,
    drop_uk01_withheld_subjects,
    drop_uk07_withheld_administrations,
    vocab_combined_rows_sql,
    vocab_combined_view_sql,
)
from vocab_growth.reporting import (
    console,
    format_duration,
    heading,
    key_value_table,
)

_started = time.perf_counter()
heading("Preparing vocabulary data")

_sources = {
    "vocab_ie_01": "./data/vocab_data_ie_01.csv",
    "vocab_ie_02": "./data/vocab_data_ie_02.csv",
    "vocab_it_01": "./data/vocab_data_it_01.csv",
    "vocab_uk_01": "./data/vocab_data_uk_01.csv",
    "vocab_uk_02": "./data/vocab_data_uk_02.csv",
    "vocab_uk_03": "./data/vocab_data_uk_03.csv",
    "vocab_uk_04": "./data/vocab_data_uk_04.csv",
    "vocab_uk_05": "./data/vocab_data_uk_05.csv",
    "vocab_us_02": "./data/vocab_data_us_02.csv",
    "vocab_uk_06": "./data/vocab_data_uk_06.csv",
    "vocab_nz_01": "./data/vocab_data_nz_01.csv",
    "vocab_es_01": "./data/vocab_data_es_01.csv",
    "vocab_uk_07": "./data/vocab_data_uk_07.csv",
    "vocab_us_01": "./data/vocab_data_us_01.csv",
    "vocab_us_03": "./data/vocab_data_us_03.csv",
}
# Allow preparation without the optional nz_01 source file.
_loaded = {
    name: pd.read_csv(path)
    for name, path in _sources.items()
    if name != "vocab_nz_01" or os.path.exists(path)
}
have_nz01 = "vocab_nz_01" in _loaded

key_value_table(
    "Loaded datasets",
    [(name, f"{len(df):,} rows × {len(df.columns)} cols") for name, df in _loaded.items()],
    value_header="Shape",
)

vocab_ie_01_df = _loaded["vocab_ie_01"]
vocab_ie_02_df = _loaded["vocab_ie_02"]

# Apply the documented ie_02 subject exclusion before creating any outputs.
# See IE02_WITHHELD_SUBJECTS for the source evidence and reinstatement rule.
vocab_ie_02_df, _ie02_subject_rows = drop_ie02_withheld_subjects(vocab_ie_02_df)
console.print(
    f"[yellow]ie_02 rows withheld as a probable data-entry error:[/yellow] "
    f"{_ie02_subject_rows}"
)

# Withhold the specified ie_02 administration while retaining the earlier visit.
# See IE02_WITHHELD_ADMINISTRATIONS for the source-specific screening decision.
vocab_ie_02_df, _ie02_withheld = drop_ie02_withheld_administrations(vocab_ie_02_df)
console.print(
    f"[yellow]ie_02 administrations withheld as internally contradictory:[/yellow] "
    f"{_ie02_withheld}"
)
vocab_it_01_df = _loaded["vocab_it_01"]

# Apply UK01_WITHHELD_SUBJECTS before merging to keep probable identifier
# collisions out of both the CSV and database. The constant records the evidence.
vocab_uk_01_df, _uk01_withheld = drop_uk01_withheld_subjects(_loaded["vocab_uk_01"])
console.print(
    f"[yellow]uk_01 rows withheld as probable homonym fusions:[/yellow] "
    f"{_uk01_withheld}"
)
vocab_uk_02_df = _loaded["vocab_uk_02"]
vocab_uk_03_df = _loaded["vocab_uk_03"]
vocab_uk_04_df = _loaded["vocab_uk_04"]
vocab_uk_05_df = _loaded["vocab_uk_05"]
vocab_us_02_df = _loaded["vocab_us_02"]
vocab_uk_06_df = _loaded["vocab_uk_06"]
vocab_es_01_df = _loaded["vocab_es_01"]

# Apply UK07_WITHHELD_ADMINISTRATIONS here and in the direct cross-tab loader.
# Keep those paths consistent while source clarification remains pending.
vocab_uk_07_df, _uk07_withheld = drop_uk07_withheld_administrations(
    _loaded["vocab_uk_07"]
)
console.print(
    f"[yellow]uk_07 administrations withheld pending source clarification:[/yellow] "
    f"{_uk07_withheld}"
)

console.print("[green]Creating DuckDB database and tables…[/green]")

db_path = "./data/vocabulary.duckdb"

# Build into a temporary file beside the target and swap it in only once the
# build has completed, so a failure partway through (a malformed source CSV, the
# large Wordbank read) cannot leave the existing database destroyed. Clear any
# stale temporary file — and DuckDB's write-ahead log beside it — from a
# previous failed run first.
db_tmp = db_path + ".tmp"
for _stale in (db_tmp, db_tmp + ".wal"):
    if os.path.exists(_stale):
        os.remove(_stale)

con = duckdb.connect(db_tmp)

con.execute(
    """
    CREATE TABLE vocab_uk_01 AS
    SELECT * FROM vocab_uk_01_df
    """
)

con.execute(
    """
    CREATE TABLE vocab_uk_02 AS
    SELECT * FROM vocab_uk_02_df
    """
)

con.execute(
    """
    CREATE TABLE vocab_ie_01 AS
    SELECT * FROM vocab_ie_01_df
    """
)

con.execute(
    """
    CREATE TABLE vocab_uk_03 AS
    SELECT * FROM vocab_uk_03_df
    """
)

con.execute(
    """
    CREATE TABLE vocab_it_01 AS
    SELECT * FROM vocab_it_01_df
    """
)

con.execute(
    """
    CREATE TABLE vocab_uk_04 AS
    SELECT * FROM vocab_uk_04_df
    """
)

con.execute(
    """
    CREATE TABLE vocab_uk_05 AS
    SELECT * FROM vocab_uk_05_df
    """
)

con.execute(
    """
    CREATE TABLE vocab_us_02 AS
    SELECT * FROM vocab_us_02_df
    """
)

con.execute(
    """
    CREATE TABLE vocab_uk_06 AS
    SELECT * FROM vocab_uk_06_df
    """
)

con.execute(
    """
    CREATE TABLE vocab_ie_02 AS
    SELECT * FROM vocab_ie_02_df
    """
)

if have_nz01:
    vocab_nz_01_df = _loaded["vocab_nz_01"]
    con.execute(
        """
        CREATE TABLE vocab_nz_01 AS
        SELECT * FROM vocab_nz_01_df
        """
    )
else:
    # Empty table with the nz_01 schema so the vocab_combined UNION still
    # resolves even when the nz_01 source file is absent.
    con.execute(
        """
        CREATE TABLE vocab_nz_01 (
            subject_id VARCHAR,
            age BIGINT,
            not_spoken_or_signed BIGINT,
            signed BIGINT,
            spoken_signed BIGINT,
            spoken BIGINT
        )
        """
    )


con.execute(
    """
    CREATE TABLE vocab_es_01 AS
    SELECT * FROM vocab_es_01_df
    """
)

con.execute(
    """
    CREATE TABLE vocab_uk_07 AS
    SELECT * FROM vocab_uk_07_df
    """
)

# us_01 (Edgin) is derived from the item-level contributor files by
# scripts/build_us01_source.py, not read out of the by-child Wordbank export: that
# export is age-truncated by Wordbank's own download page and cannot separate the
# four all-blank administrations it scores as zeros. The table carries all four
# developmental-status groups; the vocab_combined view selects Down syndrome, and
# the comparison group stays available for a matched analysis.
vocab_us_01_df = _loaded["vocab_us_01"]

con.execute(
    """
    CREATE TABLE vocab_us_01 AS
    SELECT * FROM vocab_us_01_df
    """
)

# us_03 (Fidler) is the Project CAPEabilities / Project EXPO data share: 290
# rows for 184 children on the 396-word English Words and Gestures form, up to
# two visits about a year apart. Its two response cells are mutually exclusive in
# the source (`understand_tot` + `under_say_tot` = `cdi_total`), so the prepared
# CSV carries `understood` as the inclusive total and `understood_only` as the
# exclusive cell. The second cell counts words the child says or signs, so it
# enters as `produced`, never as `spoken`. See data/vocab_data_us_03.md for the
# three over-ceiling rows, which the view's form-ceiling guard drops, and the
# older sub-sample, which the loader drops by default.
vocab_us_03_df = _loaded["vocab_us_03"]

con.execute(
    """
    CREATE TABLE vocab_us_03 AS
    SELECT * FROM vocab_us_03_df
    """
)

wordbank_child_df = pd.read_csv(
    "./data/wordbank_administration_data.csv", low_memory=False
)

con.execute(
    """
    CREATE TABLE wordbank_child AS
    SELECT * FROM wordbank_child_df
    """
)

# The view definition lives in vocab_growth.data_utils so the per-study
# transformations (notably the us_01/Edgin Wordbank form guard) are importable
# and regression-tested alongside load_combined_data.
con.execute(vocab_combined_view_sql())

# Export the vocab_combined view. This is NOT what the models consume: load_combined_data applies further
# exclusion and masking rules on top of the view and drops the `produced` column,
# so the CSV is a superset of the modelled data, with outcome values the loader
# masks.
analysis_df = con.execute("SELECT * FROM vocab_combined").df()
_unguarded_rows = con.execute(
    f"SELECT count(*) FROM ({vocab_combined_rows_sql()})"
).fetchall()[0][0]

# Same write-to-temporary-then-replace pattern as the database, so a failed
# export cannot truncate the existing CSV.
csv_path = "./data/vocab_data_merged.csv"
csv_tmp = csv_path + ".tmp"
analysis_df.to_csv(csv_tmp, index=False)
os.replace(csv_tmp, csv_path)

con.close()

os.replace(db_tmp, db_path)

key_value_table(
    "Data preparation complete",
    [
        ("Merged CSV (analysis view)", "./data/vocab_data_merged.csv"),
        ("DuckDB database", db_path),
        ("Combined rows before the form-ceiling guard", f"{_unguarded_rows:,}"),
        ("Rows in the merged CSV", f"{len(analysis_df):,}"),
        ("Elapsed", format_duration(time.perf_counter() - _started)),
    ],
)
