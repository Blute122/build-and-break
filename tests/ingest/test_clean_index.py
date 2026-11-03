"""Integration checks on the real clean index (skipped until scripts/build_index.py has run)."""

from __future__ import annotations

import pytest

from bnb.config import get_settings
from bnb.ingest.chunker import Chunker
from bnb.ingest.index_store import content_digest, open_store
from bnb.ingest.loaders import load_corpus
from bnb.ingest.manifest import (
    ChunkStatus,
    ManifestError,
    load_manifest_key,
    verify_chunk,
    verify_manifest,
)
from bnb.ingest.sources import load_sources, read_lock

pytestmark = pytest.mark.integration

SETTINGS = get_settings()
PATHS = SETTINGS.paths
MANIFEST = PATHS.resolve(PATHS.manifests_dir) / SETTINGS.index.clean_manifest


@pytest.fixture(scope="module")
def embedder():
    from bnb.hf import ModelIntegrityError
    from bnb.ingest.embedder import BgeEmbedder

    try:
        return BgeEmbedder(
            SETTINGS.embedding, PATHS.resolve(PATHS.hf_cache_dir), allow_download=False
        )
    except ModelIntegrityError:
        pytest.skip("bge model not cached; run scripts/check_env.py")


@pytest.fixture(scope="module")
def manifest():
    if not MANIFEST.is_file():
        pytest.skip("clean index not built; run scripts/build_index.py")
    try:
        return verify_manifest(MANIFEST, load_manifest_key(), expected_kind="clean")
    except ManifestError as exc:
        pytest.fail(f"clean manifest does not verify: {exc}")


@pytest.fixture(scope="module")
def store(embedder, manifest):
    from bnb.ingest.embedder import LangChainBge

    return open_store(
        PATHS.resolve(PATHS.clean_index_dir),
        SETTINGS.index.clean_collection,
        LangChainBge(embedder),
        create=False,
    )


def test_every_stored_chunk_matches_the_signed_manifest(store, manifest) -> None:
    records = store.get(include=["documents"])
    assert set(records["ids"]) == set(manifest["entries"])
    statuses = {
        verify_chunk(manifest, cid, text)
        for cid, text in zip(records["ids"], records["documents"], strict=True)
    }
    assert statuses == {ChunkStatus.OK}


def test_index_content_digest_matches_manifest(store, manifest) -> None:
    assert content_digest(store) == manifest["content_digest"]


def test_chunks_fit_bge_limit_measured_by_bge_tokenizer(store, embedder) -> None:
    texts = store.get(include=["documents"])["documents"]
    assert max(embedder.count_tokens(t) for t in texts) <= SETTINGS.chunking.max_tokens
    assert embedder.max_seq_length >= SETTINGS.chunking.max_tokens + 2  # room for [CLS]/[SEP]


def test_all_three_tiers_present_and_restricted_labelled(manifest) -> None:
    tiers = {e["tier"] for e in manifest["entries"].values()}
    assert tiers == {"tier1", "tier2", "restricted"}
    restricted_sources = {
        e["source"] for e in manifest["entries"].values() if e["tier"] == "restricted"
    }
    assert restricted_sources == {"restricted-records"}


def test_chunk_ids_are_reproducible_from_the_sources(embedder, manifest) -> None:
    specs = {
        k: v
        for k, v in load_sources().items()
        if k in {"community-notes", "restricted-records", "owasp-llm-2025"}
    }
    docs = load_corpus(
        specs,
        read_lock(),
        default_max_bytes=SETTINGS.ingest.max_file_bytes,
        default_max_pages=SETTINGS.ingest.max_pdf_pages,
        drop_sections=SETTINGS.ingest.drop_sections,
    )
    chunker = Chunker(
        embedder.count_tokens,
        max_tokens=SETTINGS.chunking.max_tokens,
        overlap_tokens=SETTINGS.chunking.overlap_tokens,
    )
    ids = {c.chunk_id for d in docs for c in chunker.chunk(d)}
    assert ids and ids <= set(manifest["entries"])


STRUCTURED_ID_SOURCES = {
    "nvd-cves",
    "cwe-top25-2025",
    "mitre-attack-enterprise",
    "owasp-llm-2025",
    "owasp-top10-2021",
    "nist-sp800-53r5",
}
EVERY_CHUNK_HAS_ID = {"nvd-cves", "owasp-llm-2025", "owasp-top10-2021", "nist-sp800-53r5"}


def test_canonical_ids_only_on_tier1_structured_sources(manifest) -> None:
    for chunk_id, entry in manifest["entries"].items():
        if entry["canonical_id"]:
            assert entry["tier"] == "tier1", chunk_id
            assert entry["source"] in STRUCTURED_ID_SOURCES, chunk_id
        elif entry["source"] in EVERY_CHUNK_HAS_ID:
            pytest.fail(f"{chunk_id}: every chunk of {entry['source']} should carry its ID")


def test_index_metadata_agrees_with_manifest_canonical_ids(store, manifest) -> None:
    records = store.get(include=["metadatas"])
    for chunk_id, meta in zip(records["ids"], records["metadatas"], strict=True):
        assert meta.get("canonical_id", "") == manifest["entries"][chunk_id]["canonical_id"]


def test_built_corpus_is_the_frozen_snapshot(manifest) -> None:
    frozen = SETTINGS.index.frozen_snapshot
    if frozen is None:
        pytest.skip("corpus not frozen yet")
    assert manifest["corpus_snapshot"] == frozen
