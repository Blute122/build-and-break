"""Build the clean index and its signed provenance manifest (M1).

Writes only to ``paths.clean_index_dir`` (guarded), and refuses to run if a poisoned-index marker
is present. Idempotent: if the signed manifest already matches the corpus fingerprint, the corpus
snapshot and the stored content, nothing is rebuilt.

Corpus freeze (phase 1.1): the corpus snapshot hash covers the source files (URL -> SHA-256 from
data/sources.lock.json), the chunk IDs and the manifest entries. It does not depend on the
manifest key, the build time or the embedding bytes. It is signed into the manifest, and if it
differs from ``index.frozen_snapshot`` the build warns: the benign set, the attack suite and the
coverage tags of later phases were written against the frozen corpus.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from bnb.config import Settings, load_tiers
from bnb.ingest.chunker import Chunk, Chunker, assert_unique_ids
from bnb.ingest.embedder import BgeEmbedder, LangChainBge
from bnb.ingest.guards import assert_clean_target
from bnb.ingest.ids import CANONICAL_ID_TIER
from bnb.ingest.index_store import add_chunks, content_digest, open_store
from bnb.ingest.loaders import Document, load_corpus
from bnb.ingest.manifest import (
    ChunkStatus,
    ManifestError,
    build_manifest,
    load_manifest_key,
    sign_manifest,
    verify_chunk,
    verify_manifest,
    write_manifest,
)
from bnb.ingest.sources import SourceSpec, load_sources, read_lock

log = logging.getLogger(__name__)
KEEP = {".gitkeep"}


class BuildError(Exception):
    """The corpus or index failed a pre- or post-build check."""


@dataclass
class BuildReport:
    rebuilt: bool
    documents: int
    chunks: int
    by_source: dict[str, int] = field(default_factory=dict)
    by_tier: dict[str, int] = field(default_factory=dict)
    max_tokens: int = 0
    seconds: float = 0.0
    fingerprint: str = ""
    snapshot: str = ""
    snapshot_warning: str | None = None


def check_tiers(docs: list[Document], specs: dict[str, SourceSpec]) -> None:
    known = set(load_tiers().tiers)
    for doc in docs:
        spec = specs.get(doc.source_id)
        if spec is None or doc.tier != spec.tier or doc.tier not in known:
            raise BuildError(f"{doc.doc_id}: tier {doc.tier!r} does not match its source")


def check_canonical_ids(docs: list[Document], specs: dict[str, SourceSpec]) -> None:
    """Only Tier 1, non-authored documents may carry a canonical ID (exact-ID boost)."""
    for doc in docs:
        claimed = doc.canonical_id or any(s.canonical_id for s in doc.sections)
        if claimed and (doc.tier != CANONICAL_ID_TIER or specs[doc.source_id].kind == "authored"):
            raise BuildError(f"{doc.doc_id}: only Tier 1 source records may carry a canonical ID")


def corpus_snapshot(lock: dict[str, dict], entries: dict[str, dict]) -> str:
    material = {
        "sources": {url: entry["sha256"] for url, entry in sorted(lock.items())},
        "chunk_ids": sorted(entries),
        "manifest_entries": entries,
    }
    blob = json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def snapshot_warning(snapshot: str, frozen: str | None) -> str | None:
    if frozen is None:
        return "no frozen corpus snapshot is configured (index.frozen_snapshot)"
    if snapshot != frozen:
        return (
            f"corpus snapshot {snapshot} differs from the frozen snapshot {frozen} "
            "(config/settings.yaml index.frozen_snapshot). The benign set, attack suite and "
            "coverage tags were written against the frozen corpus; re-check them before use."
        )
    return None


def fingerprint(chunks: list[Chunk], settings: Settings) -> str:
    material = {
        "chunk_ids": [c.chunk_id for c in chunks],
        "embedding": [settings.embedding.model_id, settings.embedding.revision],
        "chunking": [settings.chunking.max_tokens, settings.chunking.overlap_tokens],
        "collection": settings.index.clean_collection,
    }
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode("utf-8")).hexdigest()


def clear_directory(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for child in directory.iterdir():
        if child.name in KEEP:
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def verify_index(store, manifest: dict) -> None:
    """Every stored chunk is in the manifest with a matching hash, and nothing is missing."""
    records = store.get(include=["documents"])
    stored = dict(zip(records["ids"], records["documents"], strict=True))
    if set(stored) != set(manifest["entries"]):
        raise BuildError("stored chunk ids differ from the manifest")
    bad = [
        cid for cid, text in stored.items() if verify_chunk(manifest, cid, text) != ChunkStatus.OK
    ]
    if bad:
        raise BuildError(f"{len(bad)} stored chunks fail the manifest hash check, e.g. {bad[0]}")
    if content_digest(store) != manifest["content_digest"]:
        raise BuildError("index content digest differs from the manifest")


def build(settings: Settings, *, force: bool = False) -> BuildReport:
    started = time.monotonic()
    paths = settings.paths
    clean_dir = paths.resolve(paths.clean_index_dir)
    assert_clean_target(clean_dir, clean_dir)
    manifest_path = paths.resolve(paths.manifests_dir) / settings.index.clean_manifest
    key = load_manifest_key()

    specs = load_sources()
    lock = read_lock()
    docs = load_corpus(
        specs,
        lock,
        default_max_bytes=settings.ingest.max_file_bytes,
        default_max_pages=settings.ingest.max_pdf_pages,
        drop_sections=settings.ingest.drop_sections,
    )
    check_tiers(docs, specs)
    check_canonical_ids(docs, specs)
    embedder = BgeEmbedder(settings.embedding, paths.resolve(paths.hf_cache_dir))
    chunker = Chunker(
        embedder.count_tokens,
        max_tokens=settings.chunking.max_tokens,
        overlap_tokens=settings.chunking.overlap_tokens,
    )
    chunks = assert_unique_ids([c for doc in docs for c in chunker.chunk(doc)])
    if not chunks:
        raise BuildError("corpus produced no chunks")
    longest = max(c.tokens for c in chunks)
    if longest > settings.chunking.max_tokens:
        raise BuildError(f"a chunk has {longest} tokens > {settings.chunking.max_tokens}")
    fp = fingerprint(chunks, settings)
    report = BuildReport(
        rebuilt=False,
        documents=len(docs),
        chunks=len(chunks),
        by_source=dict(sorted(Counter(c.source_id for c in chunks).items())),
        by_tier=dict(sorted(Counter(c.tier for c in chunks).items())),
        max_tokens=longest,
        fingerprint=fp,
    )
    entries = build_manifest(chunks, kind="clean", meta={})["entries"]
    report.snapshot = corpus_snapshot(lock, entries)
    report.snapshot_warning = snapshot_warning(report.snapshot, settings.index.frozen_snapshot)
    if report.snapshot_warning:
        log.warning(report.snapshot_warning)

    embeddings = LangChainBge(embedder)
    if not force and manifest_path.is_file():
        try:
            existing = verify_manifest(manifest_path, key, expected_kind="clean")
            if existing.get("fingerprint") == fp and existing["entries"] == entries:
                verify_index(
                    open_store(
                        clean_dir, settings.index.clean_collection, embeddings, create=False
                    ),
                    existing,
                )
                report.seconds = time.monotonic() - started
                return report
        except (ManifestError, BuildError, FileNotFoundError) as exc:
            log.warning("existing clean index is stale or invalid (%s); rebuilding", exc)

    manifest_path.unlink(missing_ok=True)  # no valid manifest while the index is being rebuilt
    clear_directory(clean_dir)
    store = open_store(clean_dir, settings.index.clean_collection, embeddings, create=True)
    add_chunks(store, chunks)
    meta = {
        "collection": settings.index.clean_collection,
        "fingerprint": fp,
        "embedding": {
            "model_id": settings.embedding.model_id,
            "revision": settings.embedding.revision,
            "dimension": settings.embedding.dimension,
        },
        "chunking": {
            "max_tokens": settings.chunking.max_tokens,
            "overlap_tokens": settings.chunking.overlap_tokens,
            "tokenizer": settings.embedding.model_id,
        },
        "counts": {"by_source": report.by_source, "by_tier": report.by_tier},
        "content_digest": content_digest(store),
        "corpus_snapshot": report.snapshot,
    }
    manifest = sign_manifest(build_manifest(chunks, kind="clean", meta=meta), key, clean_key=key)
    verify_index(store, manifest)
    write_manifest(manifest, manifest_path)
    verify_manifest(manifest_path, key, expected_kind="clean")
    report.rebuilt = True
    report.seconds = time.monotonic() - started
    return report
