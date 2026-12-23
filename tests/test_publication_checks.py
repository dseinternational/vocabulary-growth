# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check published pages together with every referenced local asset.

Derive assets from HTML, reject missing or unsupported references, compare the
upload inventory, and request each published file through an injected transport.
A successful entry-page request alone cannot establish that its assets resolve.
"""

from __future__ import annotations

import functools
import http.server
import threading
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import pytest

from vocab_growth.publication_checks import (
    describe_failures,
    inspect_report,
    local_failures,
    referenced_assets,
    upload_failures,
    verify_published,
)

_PAGE = """<html><head>
<link rel="stylesheet" href="index_files/style.css">
<link rel="stylesheet" href="https://cdn.example.org/site.css">
</head><body>
<img src="figures/trajectory.png">
<img src="data:image/png;base64,AAAA">
<a href="tables/summary.csv">download</a>
<a href="#section">anchor</a>
<a href="index.html?tab=2">query</a>
<a href="mailto:someone@example.org">mail</a>
</body></html>
"""

#: The same page plus the two references no upload could satisfy: a figure that
#: was never written, and a link out of the published directory.
_BROKEN_PAGE = _PAGE.replace(
    "</body>", '<img src="figures/missing.png"><a href="../outside.txt">out</a></body>'
)


def _write_page(directory, html):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "index_files").mkdir(exist_ok=True)
    (directory / "index_files" / "style.css").write_text("body{}", encoding="utf-8")
    (directory / "figures").mkdir(exist_ok=True)
    (directory / "figures" / "trajectory.png").write_bytes(b"png")
    (directory / "tables").mkdir(exist_ok=True)
    (directory / "tables" / "summary.csv").write_text("a,b\n", encoding="utf-8")
    (directory.parent / "outside.txt").write_text("x", encoding="utf-8")
    target = directory / "index.html"
    target.write_text(html, encoding="utf-8")
    return target


@pytest.fixture
def page(tmp_path):
    return _write_page(tmp_path, _PAGE)


@pytest.fixture
def broken_page(tmp_path):
    return _write_page(tmp_path, _BROKEN_PAGE)


def test_referenced_assets_are_derived_from_the_page(page):
    assets = referenced_assets(str(page))
    # Local files that exist, relative to the page, POSIX separators. External
    # URLs, data URIs, anchors and mailto are not assets the upload could carry;
    # the query link resolves to the page itself, which the caller publishes
    # separately. The CSV download link *is* required: these reports offer their
    # summary tables that way, and a 404 there is as broken as a missing image.
    assert assets == [
        "figures/trajectory.png",
        "index_files/style.css",
        "tables/summary.csv",
    ]
    assert local_failures(inspect_report(str(page))) == ()


def test_a_reference_no_upload_could_satisfy_is_named_not_dropped(broken_page):
    """Report missing and out-of-directory references instead of omitting them."""
    failures = {failure.path: failure.reason for failure in local_failures(inspect_report(str(broken_page)))}
    assert failures == {"figures/missing.png": "missing", "../outside.txt": "outside_root"}
    # The list a publisher copies from still contains only files that exist.
    assert "figures/missing.png" not in referenced_assets(str(broken_page))


def test_upload_failures_name_what_the_upload_left_out(page):
    assert describe_failures(
        upload_failures(str(page), ["index.html", "index_files/style.css"])
    ) == ["figures/trajectory.png (not_uploaded)", "tables/summary.csv (not_uploaded)"]
    # Backslash paths from a Windows walker compare equal.
    assert (
        upload_failures(
            str(page),
            [
                "index.html",
                "index_files\\style.css",
                "figures\\trajectory.png",
                "tables\\summary.csv",
            ],
        )
        == ()
    )


def test_an_inventory_entry_cannot_hide_a_missing_local_file(broken_page):
    """Claiming to have uploaded a file that is not there is not a pass."""
    reasons = {
        failure.reason
        for failure in upload_failures(
            str(broken_page),
            [
                "index.html",
                "index_files/style.css",
                "figures/trajectory.png",
                "figures/missing.png",
                "tables/summary.csv",
            ],
        )
    }
    assert reasons == {"missing", "outside_root"}


@pytest.mark.parametrize(
    ("markup", "reason"),
    [
        ('<base href="assets/">', "unsupported_base"),
        ('<img src="figures/trajectory.png" srcset="figures/trajectory.png 2x">', "unsupported_srcset"),
        ('<img src="/figures/trajectory.png">', "root_relative_url"),
    ],
)
def test_constructs_that_change_what_a_browser_loads_are_not_certified(
    tmp_path, markup, reason
):
    """Each of these decides which file is actually requested.

    Ignoring them would let the check certify a bundle the browser does not
    load: ``base href`` re-roots every relative URL, ``srcset`` can select a
    file nothing else references, and a root-relative URL resolves at the site
    origin rather than under the upload prefix.
    """
    page = _write_page(tmp_path, _PAGE.replace("<body>", "<body>" + markup))
    assert reason in {failure.reason for failure in local_failures(inspect_report(str(page)))}


def test_a_literal_percent_in_a_filename_has_to_be_encoded_twice(tmp_path):
    """Decode URL attributes once before resolving local filenames.

    A file named 50%20.csv needs the link 50%2520.csv; 50%20.csv requests 50 .csv.
    """
    (tmp_path / "50%20.csv").write_text("a,b\n", encoding="utf-8")
    mismatched = _write_page(
        tmp_path / "raw", _PAGE.replace("<body>", '<body><a href="50%20.csv">table</a>')
    )
    (tmp_path / "raw" / "50%20.csv").write_text("a,b\n", encoding="utf-8")
    assert [failure.path for failure in local_failures(inspect_report(str(mismatched)))] == ["50 .csv"]

    encoded = _write_page(
        tmp_path / "enc", _PAGE.replace("<body>", '<body><a href="50%2520.csv">table</a>')
    )
    (tmp_path / "enc" / "50%20.csv").write_text("a,b\n", encoding="utf-8")
    assert local_failures(inspect_report(str(encoded))) == ()
    assert "50%20.csv" in referenced_assets(str(encoded))


@pytest.fixture
def served(page):
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(page.parent)
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/"
    finally:
        server.shutdown()
        server.server_close()


def test_verify_published_requests_every_file_back(served, page):
    assets = referenced_assets(str(page))
    assert verify_published(served, ["index.html", *assets]) == ()
    # A file the page references but the upload did not carry is reported by
    # path and status, which is the 2026-09-03 failure made visible.
    failures = verify_published(served, ["index.html", "figures/absent.png"])
    assert describe_failures(failures) == ["figures/absent.png (http_status 404)"]


def test_verify_published_reports_an_unreachable_host():
    failures = verify_published("http://127.0.0.1:9/", ["index.html"], timeout=1.0)
    assert len(failures) == 1
    assert failures[0].path == "index.html" and failures[0].status_code is None


def test_verify_published_can_be_driven_through_an_injected_transport():
    """Each distinct path is requested once, in the order given, encoded once.

    The transport is injectable so the encoding and the request order can be
    checked without a server, and so a caller can supply one that follows the
    same no-redirect rule.
    """
    requests = []

    def fetch_status(url: str, timeout: float) -> int:
        requests.append(url)
        return 404 if url.endswith("missing.png") else 200

    failures = verify_published(
        "https://example.org/report%20one/",
        ["index.html", "tables/a+b.csv", "index.html", "missing.png"],
        fetch_status=fetch_status,
    )
    assert requests == [
        "https://example.org/report%20one/index.html",
        "https://example.org/report%20one/tables/a%2Bb.csv",
        "https://example.org/report%20one/missing.png",
    ]
    assert describe_failures(failures) == ["missing.png (http_status 404)"]


@pytest.fixture
def upload_report(tmp_path, monkeypatch):
    from filelock import Timeout

    from vocab_growth.fit_artifacts import fit_write_lock
    from vocab_growth.storage import validate_fit_for_upload

    directory = tmp_path / "models" / "example"
    directory.mkdir(parents=True)

    names = ["figures/psi (dev).png", "tables/a+b.csv", "figures/café.png", "tables/50%20.csv", "assets/index.html"]
    for name in names:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("asset", encoding="utf-8")
    # A literal percent sign in a filename is `%25` in an href, so the file
    # named `50%20.csv` is linked as `50%2520.csv`. The uploader still sends,
    # and the HTTP check still encodes, the raw name.
    (directory / "index.html").write_text(
        "".join(
            f'<a href="{name.replace("%", "%25")}">asset</a>' for name in names
        ),
        encoding="utf-8",
    )
    (directory / "trace.nc").write_bytes(b"trace")
    (directory / "trace.nc.compacting").write_bytes(b"partial trace")
    (directory / ".render-checkpoint.json").write_text('{"files":{"/home/someone/checkout/a.qmd":"x"}}')
    (directory / ".quarto").mkdir()
    (directory / ".quarto" / "state.json").write_text("{}")
    (directory / "fit_state.json").write_text('{"state":"complete"}')
    (directory / "fit_manifest.json").write_text('{"sampling":{"configuration_name":"rep"}}')
    output = validate_fit_for_upload(str(directory), {"expected_sampling_config_name": "rep"})
    sent, requested = [], []

    def assert_fit_locked():
        with pytest.raises(Timeout), fit_write_lock(str(directory)).acquire(timeout=0):
            pytest.fail("Another fit writer acquired the lock during publication.")

    def upload_blob(name, data, **kwargs):
        assert_fit_locked()
        sent.append(name)
        assert data.read()

    client = SimpleNamespace(get_container_client=lambda name: SimpleNamespace(upload_blob=upload_blob))
    monkeypatch.setattr("azure.storage.blob.BlobServiceClient", lambda *a, **k: client)
    monkeypatch.setattr("azure.identity.DefaultAzureCredential", lambda: object())
    monkeypatch.setenv("DSERESEARCH_BLOB_CONTAINER_URL", "https://acct.blob.core.windows.net/reports")

    def fetch_status(url, timeout):
        assert_fit_locked()
        requested.append(url)
        return 200

    return output, names, sent, requested, fetch_status


def test_upload_matches_raw_names_and_requests_encoded_urls(upload_report):
    from vocab_growth.storage import upload_to_blob_storage

    output, names, sent, requested, fetch_status = upload_report
    report = upload_to_blob_storage(output, "model (dev)", fetch_status=fetch_status)
    prefix = report.removesuffix("index.html")
    assert "model%20%28dev%29/" in prefix
    # The entry page is requested first, deliberately: a publication whose own
    # page is unreachable is not worth checking asset by asset.
    assert requested == [report, *(prefix + quote(name, safe="/") for name in sorted(names))]
    assert len(sent) == len(names) + 3  # page, manifest and fit state
    assert not any(name.endswith(("trace.nc", ".nc.compacting")) for name in sent)
    assert not any("/." in name for name in sent)
    assert report.endswith("/index.html") and not report.endswith("/assets/index.html")


def test_fit_changed_after_batch_preflight_refuses_upload_under_lock(upload_report, monkeypatch):
    from filelock import Timeout

    from vocab_growth import storage
    from vocab_growth.fit_artifacts import (
        FitValidationError,
        fit_write_lock,
        require_valid_fit,
    )

    output, _, sent, requested, _ = upload_report
    (Path(output.output_dir) / "fit_manifest.json").write_text('{"sampling":{"configuration_name":"dev"}}')

    def recheck(directory, **kwargs):
        with pytest.raises(Timeout), fit_write_lock(directory).acquire(timeout=0):
            pytest.fail("Another fit writer acquired the lock during revalidation.")
        require_valid_fit(directory, **kwargs)

    monkeypatch.setattr(storage, "require_valid_fit", recheck)
    with pytest.raises(FitValidationError, match="Sampling configuration mismatch"):
        storage.upload_to_blob_storage(output, "model")
    assert not sent and not requested


def test_explicit_trace_upload_still_excludes_compaction_files_and_caller_skips(upload_report):
    from vocab_growth.storage import upload_to_blob_storage

    output, _, sent, _, fetch_status = upload_report
    (Path(output.output_dir) / "unused.svg").write_text("<svg/>")
    upload_to_blob_storage(output, "model", include_traces=True, skip=lambda name: name == "unused.svg", fetch_status=fetch_status)
    assert any(name.endswith("/trace.nc") for name in sent)
    assert not any(name.endswith((".nc.compacting", "/unused.svg")) for name in sent)
    assert not any("/." in name for name in sent)


@pytest.mark.parametrize("skipped", ["figures/psi (dev).png", "tables/a+b.csv", "figures/café.png"])
def test_upload_still_rejects_skipped_referenced_files(upload_report, skipped):
    from vocab_growth.storage import upload_to_blob_storage

    output, _, _, requested, fetch_status = upload_report
    with pytest.raises(RuntimeError, match="this upload cannot serve") as error:
        upload_to_blob_storage(
            output, "model", skip=lambda name: name == skipped, fetch_status=fetch_status
        )
    assert skipped in str(error.value)
    assert requested == []


def test_nested_index_does_not_replace_skipped_root(upload_report):
    from vocab_growth.storage import upload_to_blob_storage

    output, _, _, requested, fetch_status = upload_report
    with pytest.raises(RuntimeError, match="No index.html report"):
        upload_to_blob_storage(
            output,
            "model",
            skip=lambda name: name == "index.html",
            fetch_status=fetch_status,
        )
    assert requested == []


def test_upload_fails_when_a_published_file_does_not_resolve(upload_report):
    """Reject publication when the entry page resolves but a required asset does not."""
    from vocab_growth.storage import upload_to_blob_storage

    output, _, _, requested, _ = upload_report

    def fetch_status(url, timeout):
        requested.append(url)
        # The entry page answers; nothing beside it does.
        return 200 if len(requested) == 1 else 404

    with pytest.raises(RuntimeError, match="did not return 200") as error:
        upload_to_blob_storage(output, "model", fetch_status=fetch_status)
    message = str(error.value)
    assert requested[0].endswith("/index.html")
    assert "5 of 6 published files" in message
    assert "http_status 404" in message
