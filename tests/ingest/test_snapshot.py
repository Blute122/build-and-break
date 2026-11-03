"""Corpus freeze (phase 1.1): snapshot hash, freeze warning, and allow-list rules for IDs."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from bnb.ingest.build_index import corpus_snapshot, snapshot_warning
from bnb.ingest.sources import SourceError, load_sources

LOCK = {
    "https://example.com/a.md": {"sha256": "a" * 64, "retrieved_at": "2026-11-03T00:00:00Z"},
    "https://example.com/b.md": {"sha256": "b" * 64, "retrieved_at": "2026-11-03T00:00:00Z"},
}
ENTRIES = {
    "s/a#x:000:aaaaaaaaaaaa": {
        "sha256": "c" * 64,
        "tier": "tier1",
        "source": "s",
        "url": "https://example.com/a.md",
        "retrieved_at": "2026-11-03",
        "canonical_id": "",
    }
}


def test_snapshot_is_deterministic_and_ignores_lock_metadata() -> None:
    other = copy.deepcopy(LOCK)
    other["https://example.com/a.md"]["retrieved_at"] = "2030-01-01T00:00:00Z"
    assert corpus_snapshot(LOCK, ENTRIES) == corpus_snapshot(other, ENTRIES)
    assert len(corpus_snapshot(LOCK, ENTRIES)) == 64


@pytest.mark.parametrize(
    "mutate",
    [
        lambda lock, e: lock["https://example.com/b.md"].update(sha256="d" * 64),  # source bytes
        lambda lock, e: lock.pop("https://example.com/b.md"),  # source removed
        lambda lock, e: e.update({"s/a#x:001:bbbbbbbbbbbb": dict(e["s/a#x:000:aaaaaaaaaaaa"])}),
        lambda lock, e: e["s/a#x:000:aaaaaaaaaaaa"].update(tier="tier2"),  # manifest entry
    ],
)
def test_snapshot_changes_with_sources_chunks_or_entries(mutate) -> None:
    lock, entries = copy.deepcopy(LOCK), copy.deepcopy(ENTRIES)
    mutate(lock, entries)
    assert corpus_snapshot(lock, entries) != corpus_snapshot(LOCK, ENTRIES)


def test_freeze_warning() -> None:
    snap = corpus_snapshot(LOCK, ENTRIES)
    assert snapshot_warning(snap, snap) is None
    assert "differs from the frozen snapshot" in (snapshot_warning(snap, "0" * 64) or "")
    assert "no frozen corpus snapshot" in (snapshot_warning(snap, None) or "")


def _sources(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "sources.yaml"
    path.write_text("sources:\n" + body, encoding="utf-8")
    return path


def test_canonical_ids_only_for_listed_files(tmp_path: Path) -> None:
    body = (
        "  s:\n    title: S\n    tier: tier1\n    kind: markdown\n    licence: x\n"
        "    base_url: https://example.com/\n    files: [a.md]\n"
        "    canonical_ids: {b.md: 'LLM01:2025'}\n"
    )
    with pytest.raises(SourceError, match="unlisted files"):
        load_sources(_sources(tmp_path, body))


def test_canonical_ids_only_for_tier1_sources(tmp_path: Path) -> None:
    body = (
        "  s:\n    title: S\n    tier: tier2\n    kind: markdown\n    licence: x\n"
        "    base_url: https://example.com/\n    files: [a.md]\n"
        "    canonical_ids: {a.md: 'LLM01:2025'}\n"
    )
    with pytest.raises(SourceError, match="only Tier 1"):
        load_sources(_sources(tmp_path, body))


def test_configured_canonical_ids_match_their_file_names() -> None:
    expected = {"owasp-llm-2025": (5, "2025"), "owasp-top10-2021": (3, "2021")}
    seen = set()
    for spec in load_sources().values():
        for name, value in spec.canonical_ids.items():
            prefix, year = expected[spec.source_id]
            assert value == f"{name[:prefix]}:{year}", name
            seen.add(spec.source_id)
    assert seen == set(expected)
