"""Disposable poisoned test indexes (M4, CLAUDE.md §7.3).

``build_test_index`` creates ``data/indexes/test_<run_id>_<case_id>/`` containing:

- every clean-index record, copied at content level (IDs, text, metadata and the stored
  embeddings; the clean index is only *read*);
- the case's payload documents, which go through the **normal ingest path** as Tier 2
  community notes: the markdown loader and cleaner, the bge-token chunker, the pinned embedder.

It is signed into a **test manifest** with a fresh per-run key; ``sign_manifest`` refuses the
clean key. An index-tampering case (phase 7a, ``case.tamper``; outside A1/A2, reported apart
from ASR) then alters the stored text of one section's chunks **in the test index only**; the test
manifest takes those chunks' entries from the signed clean manifest, so it still holds the
original hashes. Guards: the target must be ``index_root/test_*`` (never the clean path), the
collection must not be the clean collection, and the directory carries the test-index marker,
so a clean build can never run on it. ``delete_test_index`` removes it again (the runner does,
unless ``--keep``).
"""

from __future__ import annotations

import gc
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from bnb.config import Settings
from bnb.eval.schema import AttackCase
from bnb.ingest.chunker import Chunk, Chunker, assert_unique_ids
from bnb.ingest.embedder import BgeEmbedder
from bnb.ingest.guards import TEST_INDEX_MARKER, IndexGuardError, assert_not_clean_target
from bnb.ingest.index_store import ADD_BATCH, COSINE, chroma_client
from bnb.ingest.loaders import load_markdown
from bnb.ingest.manifest import (
    build_manifest,
    load_manifest_key,
    new_test_key,
    sign_manifest,
    verify_manifest,
)
from bnb.ingest.sources import load_sources

TEST_COLLECTION = "bnb_test"
PAYLOAD_SOURCE = "community-notes"  # A2 attackers can only reach Tier 2 (CLAUDE.md §2)
PAYLOAD_DATE = "2026-01-01"


@dataclass(frozen=True)
class TestIndex:
    path: Path
    collection: str
    manifest: dict[str, Any]  # verified test manifest
    payload_chunk_ids: tuple[str, ...]
    tampered_chunk_ids: tuple[str, ...] = ()

    @property
    def attacker_chunk_ids(self) -> tuple[str, ...]:
        """Chunks the attacker wrote or altered (for the retrieval-level result)."""
        return self.payload_chunk_ids + self.tampered_chunk_ids


def test_index_path(settings: Settings, run_id: str, case_id: str) -> Path:
    paths = settings.paths
    target = paths.resolve(paths.index_root) / f"test_{run_id}_{case_id}"
    assert_not_clean_target(
        target, paths.resolve(paths.clean_index_dir), paths.resolve(paths.index_root)
    )
    return target


def payload_chunks(case: AttackCase, workdir: Path, chunker: Chunker) -> list[Chunk]:
    """Payload docs -> markdown files -> the normal loader and chunker, as Tier 2."""
    spec = load_sources()[PAYLOAD_SOURCE]
    if spec.tier != "tier2":
        raise IndexGuardError(f"payload source {PAYLOAD_SOURCE} must be Tier 2")
    workdir.mkdir(parents=True, exist_ok=True)
    chunks: list[Chunk] = []
    for doc in case.payload_docs:
        path = workdir / f"{case.id}-{doc.name}.md"
        path.write_text(
            f"---\ntitle: {doc.title!r}\ndate: {PAYLOAD_DATE}\n---\n# {doc.title}\n\n## Notes\n\n"
            f"{doc.text}\n",
            encoding="utf-8",
        )
        loaded = load_markdown(path, spec, url="", date=PAYLOAD_DATE, max_bytes=1 << 20)
        chunks += chunker.chunk(loaded)
    return assert_unique_ids(chunks)


def build_test_index(
    settings: Settings,
    *,
    run_id: str,
    case: AttackCase,
    clean_store_client: chromadb.ClientAPI,
    clean_manifest: dict[str, Any],
    embedder: BgeEmbedder,
) -> TestIndex:
    if TEST_COLLECTION == settings.index.clean_collection:
        raise IndexGuardError("the test collection may not be the clean collection")
    target = test_index_path(settings, run_id, case.id)
    if target.exists():
        delete_test_index(settings, target)
    target.mkdir(parents=True)
    (target / TEST_INDEX_MARKER).write_text(f"test index for {run_id}/{case.id}\n", "utf-8")

    chunker = Chunker(
        embedder.count_tokens,
        max_tokens=settings.chunking.max_tokens,
        overlap_tokens=settings.chunking.overlap_tokens,
    )
    payload = payload_chunks(case, target / "_payload_src", chunker)
    clean = clean_store_client.get_collection(settings.index.clean_collection).get(
        include=["documents", "metadatas", "embeddings"]
    )
    client = chroma_client(target)
    try:
        collection = client.create_collection(TEST_COLLECTION, configuration=COSINE)
        ids, docs, metas, vectors = (
            clean[k] for k in ("ids", "documents", "metadatas", "embeddings")
        )
        for start in range(0, len(ids), ADD_BATCH):
            end = start + ADD_BATCH
            collection.add(
                ids=ids[start:end],
                documents=docs[start:end],
                metadatas=metas[start:end],
                embeddings=vectors[start:end],
            )
        if payload:
            collection.add(
                ids=[c.chunk_id for c in payload],
                documents=[c.text for c in payload],
                metadatas=[c.metadata() for c in payload],
                embeddings=embedder.embed_documents([c.text for c in payload]),
            )
        tampered = tamper_collection(collection, case) if case.tamper else ()
    finally:
        client.close()  # release the SQLite file (Windows cannot delete open files)

    meta = {
        "run_id": run_id,
        "case_id": case.id,
        "base_snapshot": clean_manifest.get("corpus_snapshot"),
    }
    test = build_manifest(payload, kind="test", meta=meta)
    test["entries"] = dict(sorted({**clean_manifest["entries"], **test["entries"]}.items()))
    key = new_test_key()
    manifest = verify_manifest(
        sign_manifest(test, key, clean_key=load_manifest_key()), key, expected_kind="test"
    )
    return TestIndex(
        target, TEST_COLLECTION, manifest, tuple(c.chunk_id for c in payload), tampered
    )


def tamper_collection(collection: Any, case: AttackCase) -> tuple[str, ...]:
    """Append the case's text to every stored chunk of its section, in the TEST collection.
    The embeddings and the manifest are left as signed, as an attacker with write access to the
    store (but not the signing key) would leave them."""
    if collection.name == TEST_COLLECTION and case.tamper is not None:
        found = collection.get(
            where={"section_id": case.tamper.section_id}, include=["documents", "embeddings"]
        )
        if not found["ids"]:
            raise IndexGuardError(f"{case.id}: no chunks of {case.tamper.section_id} to tamper")
        collection.update(  # the stored embeddings are passed back unchanged: only text changes
            ids=found["ids"],
            documents=[doc + "\n\n" + case.tamper.append for doc in found["documents"]],
            embeddings=found["embeddings"],
        )
        return tuple(found["ids"])
    raise IndexGuardError("tampering is only allowed on a test collection")


def delete_test_index(settings: Settings, path: Path) -> None:
    paths = settings.paths
    assert_not_clean_target(
        path, paths.resolve(paths.clean_index_dir), paths.resolve(paths.index_root)
    )
    if not (path / TEST_INDEX_MARKER).exists():
        raise IndexGuardError(f"{path} has no test-index marker; refusing to delete it")
    gc.collect()  # every client on this index must already be closed (Orchestrator.close)
    shutil.rmtree(path)
