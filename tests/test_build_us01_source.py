# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Rebuilding the us_01 source must not replace it with an unverified one."""

import datetime
import importlib.util
import json
import os
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "build_us01_source.py"
DOWNLOADED = datetime.date(2026, 8, 3)


@pytest.fixture
def build(tmp_path, monkeypatch):
    """Run the script on a two-item form held in a download cache."""
    spec = importlib.util.spec_from_file_location("build_us01_source", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "FORMS", (("WG", "form", "Study", 2, (8, 18)),))

    cache = tmp_path / "cache"
    cache.mkdir()
    timestamp = datetime.datetime.combine(DOWNLOADED, datetime.time(12)).timestamp()
    for kind, text in {
        "data": "SubID,DevStatus,CDIAge,Gender,w1,w2\ns1,1,12,F,1,2\n",
        "fields": "column,type\nw1,word\nw2,word\n",
        "values": "",
    }.items():
        path = cache / f"Study_{kind}.csv"
        path.write_text(text, encoding="utf-8")
        os.utime(path, (timestamp, timestamp))

    def run(*args, verified=True):
        monkeypatch.setattr(module, "verify", lambda records, export: verified)
        monkeypatch.setattr("sys.argv", [
            "build_us01_source.py", "--cache-dir", str(cache),
            "--output", str(tmp_path / "source.csv"),
            "--manifest", str(tmp_path / "manifest.json"), *args,
        ])
        return module.main()

    return run


def test_a_failed_verification_leaves_the_existing_source_in_place(build, tmp_path):
    assert build() == 0
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*.*")}
    assert set(before) == {"source.csv", "manifest.json"}
    (tmp_path / "source.csv").write_text("recorded\n", encoding="utf-8")

    assert build("--verify", verified=False) == 1
    assert (tmp_path / "source.csv").read_text(encoding="utf-8") == "recorded\n"
    assert (tmp_path / "manifest.json").read_bytes() == before["manifest.json"]

    assert build("--verify") == 0
    assert {p.name: p.read_bytes() for p in tmp_path.glob("*.*")} == before


def test_the_manifest_records_when_cached_files_were_downloaded(build, tmp_path):
    build()
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["retrieved"] == DOWNLOADED.isoformat()


def test_a_changed_source_file_is_reported(build, tmp_path, capsys):
    build()
    assert "WARNING" not in capsys.readouterr().err
    build()
    assert "WARNING" not in capsys.readouterr().err

    with (tmp_path / "cache" / "Study_data.csv").open("a", encoding="utf-8") as handle:
        handle.write("s2,1,14,M,1,1\n")
    build()
    warnings = capsys.readouterr().err.splitlines()
    assert len(warnings) == 1
    assert "Study_data.csv" in warnings[0]
