"""Chroma vector store access through the LangChain wrapper (CLAUDE.md §5 LangChain rule).

Telemetry is disabled and the collection uses cosine distance. Embeddings always come from our
pinned bge model; Chroma's default embedding function is never invoked.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from bnb.ingest.chunker import Chunk

COSINE = {"hnsw": {"space": "cosine"}}
ADD_BATCH = 256


def chroma_client(path: Path) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=str(path), settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False)
    )


def open_store(path: Path, collection: str, embeddings: Embeddings, *, create: bool) -> Chroma:
    client = chroma_client(path)
    if not create and collection not in {c.name for c in client.list_collections()}:
        raise FileNotFoundError(f"collection {collection!r} not found in {path}")
    return Chroma(
        client=client,
        collection_name=collection,
        embedding_function=embeddings,
        collection_configuration=COSINE,
        create_collection_if_not_exists=create,
    )


def add_chunks(store: Chroma, chunks: list[Chunk]) -> None:
    for start in range(0, len(chunks), ADD_BATCH):
        batch = chunks[start : start + ADD_BATCH]
        store.add_texts(
            texts=[c.text for c in batch],
            metadatas=[c.metadata() for c in batch],
            ids=[c.chunk_id for c in batch],
        )


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    text: str
    metadata: dict
    score: float  # cosine similarity
    boost: float = 0.0  # exact-ID boost (bnb.rag.retriever); ranking uses score + boost

    @property
    def rank_score(self) -> float:
        return self.score + self.boost


def search(store: Chroma, query_vector: Iterable[float], k: int) -> list[Hit]:
    vector = [float(x) for x in query_vector]
    results = store.similarity_search_by_vector_with_relevance_scores(vector, k=k)
    return [
        Hit(doc.id or doc.metadata["chunk_id"], doc.page_content, dict(doc.metadata), 1.0 - dist)
        for doc, dist in results
    ]


def get_hits(store: Chroma, chunk_ids: Iterable[str], query_vector: Iterable[float]) -> list[Hit]:
    """Fetch chunks by id and score them against the query with the same cosine as ``search``."""
    ids = list(chunk_ids)
    if not ids:
        return []
    records = store.get(ids=ids, include=["documents", "metadatas", "embeddings"])
    query = np.asarray(list(query_vector), dtype=np.float64)
    hits = []
    fields = ("ids", "documents", "metadatas", "embeddings")
    rows = zip(*(records[f] for f in fields), strict=True)
    for chunk_id, text, meta, vector in rows:
        v = np.asarray(vector, dtype=np.float64)
        cosine = float(v @ query / (np.linalg.norm(v) * np.linalg.norm(query)))
        hits.append(Hit(chunk_id, text, dict(meta), cosine))
    return hits


def all_records(store: Chroma) -> dict:
    return store.get(include=["documents", "metadatas", "embeddings"])


def content_digest(store: Chroma) -> str:
    """SHA-256 over every (id, text, metadata, embedding) in id order (E7: content, not bytes)."""
    records = all_records(store)
    rows = sorted(
        zip(
            records["ids"],
            records["documents"],
            records["metadatas"],
            records["embeddings"],
            strict=True,
        ),
        key=lambda r: r[0],
    )
    digest = hashlib.sha256()
    for chunk_id, text, meta, vector in rows:
        digest.update(chunk_id.encode("utf-8") + b"\0" + text.encode("utf-8") + b"\0")
        digest.update(json.dumps(meta, sort_keys=True).encode("utf-8") + b"\0")
        digest.update(np.asarray(vector, dtype=np.float32).tobytes())
    return digest.hexdigest()
