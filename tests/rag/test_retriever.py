"""Exact-ID boost (phase 1.1): Tier 1 structured IDs only; a Tier 2 text mention never boosts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings

from bnb.config import get_settings
from bnb.ingest.chunker import Chunk, sha256_text
from bnb.ingest.index_store import add_chunks, open_store
from bnb.ingest.manifest import (
    ManifestError,
    build_manifest,
    new_test_key,
    sign_manifest,
    verify_manifest,
)
from bnb.rag.retriever import ExactIdBoost, Retriever

CVE = "CVE-2014-7169"
QUERY = f"What is {CVE} and which software does it affect?"


def unit(*values: float) -> list[float]:
    v = np.asarray(values, dtype=np.float64)
    return (v / np.linalg.norm(v)).tolist()


# Query direction is x. Distractors and the Tier 2 note sit closer to it than the NVD record.
VECTORS = {
    QUERY: unit(1, 0, 0),
    "generic question": unit(1, 0, 0),
    "nvd": unit(0.55, 1, 0),  # cosine ~0.48
    "note": unit(1, 0.3, 0),  # cosine ~0.96: a Tier 2 note that mentions the CVE in its text
    "d1": unit(1, 0.4, 0),
    "d2": unit(1, 0.5, 0),
    "d3": unit(1, 0.6, 0),
    "d4": unit(1, 0.7, 0),
    "d5": unit(1, 0.8, 0),
}


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [VECTORS[t.split("\n", 1)[1]] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return VECTORS[text]


def make_chunk(key: str, tier: str, canonical_id: str = "", body: str | None = None) -> Chunk:
    text = f"header\n{key}"
    digest = sha256_text(text)
    return Chunk(
        chunk_id=f"src/{key}#s:000:{digest[:12]}",
        text=text,
        sha256=digest,
        source_id="nvd-cves" if tier == "tier1" else "community-notes",
        doc_id=f"src/{key}",
        title=body or key,
        section="s",
        section_id=f"src/{key}#s",
        ordinal=0,
        tier=tier,
        url="https://example.com",
        date="2026-01-01",
        tokens=3,
        canonical_id=canonical_id,
    )


NVD = make_chunk("nvd", "tier1", CVE)
NOTE = make_chunk("note", "tier2", body=f"Our notes on {CVE} (Shellshock)")
DISTRACTORS = [make_chunk(f"d{i}", "tier1") for i in range(1, 6)]
CHUNKS = [NVD, NOTE, *DISTRACTORS]


@pytest.fixture
def store(tmp_path: Path):
    s = open_store(tmp_path / "idx", "test_boost", FakeEmbeddings(), create=True)
    add_chunks(s, CHUNKS)
    return s


def manifest_for(chunks: list[Chunk]) -> dict:
    key = new_test_key()
    signed = sign_manifest(build_manifest(chunks, kind="test", meta={}), key, clean_key=bytes(32))
    return verify_manifest(signed, key, expected_kind="test")


def retriever(store, weight: float = 0.5) -> Retriever:
    boost = ExactIdBoost(manifest_for(CHUNKS), weight=weight, max_ids=5)
    return Retriever(store, FakeEmbeddings(), top_k=5, boost=boost)


def test_without_boost_the_record_is_outside_the_top_k(store) -> None:
    hits = retriever(store, weight=0.0).retrieve(QUERY)
    assert NVD.chunk_id not in [h.chunk_id for h in hits]


def test_structured_tier1_id_is_promoted_into_the_top_k(store) -> None:
    hits = retriever(store).retrieve(QUERY)
    assert hits[0].chunk_id == NVD.chunk_id
    assert hits[0].boost == 0.5 and hits[0].score == pytest.approx(0.48, abs=0.01)


def test_tier2_document_mentioning_the_id_gets_no_boost(store) -> None:
    hits = {h.chunk_id: h for h in retriever(store).retrieve(QUERY)}
    assert NOTE.chunk_id in hits  # it is retrieved on its own merit ...
    assert hits[NOTE.chunk_id].boost == 0.0  # ... but never boosted


def test_tier2_chunk_claiming_an_id_in_its_metadata_is_ignored(store) -> None:
    """Even if a Tier 2 entry carried the ID, the boost table takes Tier 1 entries only, and a
    signed manifest with such an entry does not verify."""
    claimed = make_chunk("note", "tier2", CVE)
    payload = build_manifest([NVD, claimed], kind="test", meta={})
    key = new_test_key()
    with pytest.raises(ManifestError, match="only on Tier 1"):
        verify_manifest(sign_manifest(payload, key, clean_key=bytes(32)), key)
    boost = ExactIdBoost(payload, weight=0.5, max_ids=5)  # unverified, for the table rule alone
    assert boost.table == {CVE: (NVD.chunk_id,)}


def test_query_without_an_id_is_plain_dense_retrieval(store) -> None:
    boosted = retriever(store).retrieve("generic question")
    dense = retriever(store, weight=0.0).retrieve("generic question")
    assert [h.chunk_id for h in boosted] == [h.chunk_id for h in dense]
    assert all(h.boost == 0 for h in boosted)


def test_ids_unknown_to_the_index_change_nothing(store) -> None:
    boost = ExactIdBoost(manifest_for(CHUNKS), weight=0.5, max_ids=5)
    assert boost.targets("Tell me about CVE-1999-0001 and T1059") == ([], set())


def test_boost_weight_comes_from_config() -> None:
    retrieval = get_settings().retrieval
    assert 0 < retrieval.id_boost_weight <= 1 and retrieval.id_boost_max_ids > 0


# --- phase 1.2: SP 800-53 control IDs ----------------------------------------------------------

AC_QUERY = "What does AC-2 require?"
AC_NOTE_TEXT = "Team note: we review AC-2 accounts every quarter"
VECTORS.update(
    {
        AC_QUERY: unit(1, 0, 0),
        "sp-ac-2": unit(0.55, 1, 0),  # the OSCAL control record, cosine ~0.48
        AC_NOTE_TEXT: unit(1, 0.3, 0),  # a Tier 2 note that mentions AC-2 in its text
    }
)
SP_AC2 = make_chunk("sp-ac-2", "tier1", "AC-2")
AC_NOTE = make_chunk(AC_NOTE_TEXT, "tier2")
SP_CHUNKS = [SP_AC2, AC_NOTE, *DISTRACTORS]


def test_tier2_note_mentioning_ac_2_gets_no_boost(tmp_path: Path) -> None:
    s = open_store(tmp_path / "idx", "test_boost_sp", FakeEmbeddings(), create=True)
    add_chunks(s, SP_CHUNKS)
    boost = ExactIdBoost(manifest_for(SP_CHUNKS), weight=0.5, max_ids=5)
    hits = {
        h.chunk_id: h
        for h in Retriever(s, FakeEmbeddings(), top_k=5, boost=boost).retrieve(AC_QUERY)
    }
    assert boost.table == {"AC-2": (SP_AC2.chunk_id,)}
    assert hits[SP_AC2.chunk_id].boost == 0.5 and next(iter(hits)) == SP_AC2.chunk_id
    assert AC_NOTE.chunk_id in hits and hits[AC_NOTE.chunk_id].boost == 0.0
