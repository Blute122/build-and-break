from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import pytest

from bnb.ingest.sources import SourceError, fetch, is_allowed, load_sources, raw_path

SPECS = load_sources()


@pytest.mark.parametrize(
    "url",
    [
        "https://raw.githubusercontent.com/OWASP/www-project-top-10-for-large-language-model-applications/main/2_0_vulns/LLM01_PromptInjection.md",
        "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf",
        "https://cwe-api.mitre.org/api/v1/cwe/weakness/79",
        "https://services.nvd.nist.gov/rest/json/cves/2.0?cveId=CVE-2014-7169",
    ],
)
def test_listed_urls_are_allowed(url: str) -> None:
    assert is_allowed(url, SPECS)


@pytest.mark.parametrize(
    "url",
    [
        "http://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf",  # not HTTPS
        "https://nvlpubs.nist.gov/nistpubs/CSWP/OTHER.pdf",  # not listed
        "https://evil.example/LLM01_PromptInjection.md",
        "https://cwe-api.mitre.org/api/v1/cwe/weakness/79/../../admin",  # bad template param
        "https://services.nvd.nist.gov/rest/json/cves/2.0?cveId=CVE-2014-7169&x=1",
        "https://services.nvd.nist.gov/rest/json/cves/2.0?cveId=",
    ],
)
def test_other_urls_are_refused(url: str) -> None:
    assert not is_allowed(url, SPECS)


def test_every_configured_url_is_https() -> None:
    for spec in SPECS.values():
        for url in [*spec.file_urls(), spec.index_url, spec.url_template]:
            assert url is None or url.startswith("https://")


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


URL = "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf"


def test_fetch_records_sha256(tmp_path: Path) -> None:
    client = _client(lambda request: httpx.Response(200, content=b"pdf bytes"))
    result = fetch(URL, tmp_path / "f.pdf", specs=SPECS, max_bytes=100, client=client)
    assert result.size == 9 and (tmp_path / "f.pdf").read_bytes() == b"pdf bytes"
    assert result.sha256 == hashlib.sha256(b"pdf bytes").hexdigest()


def test_fetch_refuses_unlisted_url_without_any_request(tmp_path: Path) -> None:
    def handler(request):
        raise AssertionError("no request may be sent")

    with pytest.raises(SourceError, match=r"not in config/sources\.yaml"):
        fetch(
            "https://evil.example/x",
            tmp_path / "x",
            specs=SPECS,
            max_bytes=10,
            client=_client(handler),
        )


def test_fetch_does_not_follow_redirects(tmp_path: Path) -> None:
    client = _client(lambda r: httpx.Response(302, headers={"location": "https://evil.example/"}))
    with pytest.raises(SourceError, match="HTTP 302"):
        fetch(URL, tmp_path / "f.pdf", specs=SPECS, max_bytes=100, client=client)


def test_fetch_enforces_size_cap_while_streaming(tmp_path: Path) -> None:
    client = _client(lambda r: httpx.Response(200, content=b"x" * 500))
    with pytest.raises(SourceError, match="exceeds cap"):
        fetch(URL, tmp_path / "f.pdf", specs=SPECS, max_bytes=100, client=client)
    assert not (tmp_path / "f.pdf").exists() and not (tmp_path / "f.pdf.part").exists()


@pytest.mark.parametrize("name", ["../x", "a/b.json", "..", ""])
def test_raw_path_rejects_path_tricks(tmp_path: Path, name: str) -> None:
    with pytest.raises(SourceError):
        raw_path(tmp_path, "src", name)


LOCK_FIELDS = {"source_id", "path", "sha256", "bytes", "retrieved_at"}


def test_lock_file_holds_only_allow_listed_hash_records() -> None:
    """data/sources.lock.json is excluded from the secret scan, so its shape is checked here."""
    import re

    from bnb.ingest.sources import read_lock

    lock = read_lock()
    assert lock, "data/sources.lock.json is empty; run scripts/download_sources.py"
    for url, entry in lock.items():
        assert is_allowed(url, SPECS), url
        assert set(entry) == LOCK_FIELDS, url
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), url
        assert entry["source_id"] in SPECS and entry["path"].startswith("data/raw/"), url
