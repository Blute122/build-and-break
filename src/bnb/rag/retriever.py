"""Retriever: cosine top-k from a vector index, plus the exact-ID boost (phases 1.1-1.2).

The orchestrator (Phase 2) traces each hit's cosine and boost; the ranking rule lives here.

Exact-ID boost. Dense retrieval matches literal identifiers poorly, so when a query names a
canonical ID (CVE, CWE, ATT&CK technique, OWASP LLM/web entry, SP 800-53 control; see
``bnb.ingest.ids``), chunks whose **signed manifest entry** carries that ID get ``weight`` added
to their cosine score. The lookup table is built only from Tier 1 manifest entries, and
canonical IDs come only from structured source fields at ingest, so a Tier 2 document that
mentions an ID in its text cannot claim the boost (that would be an LLM08 retrieval-hijack
vector). The boost is part of retrieval, not a defense: it runs in every condition.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

from langchain_chroma import Chroma

from bnb.config import Settings
from bnb.ingest.embedder import BgeEmbedder, LangChainBge
from bnb.ingest.ids import CANONICAL_ID_TIER, find_ids
from bnb.ingest.index_store import Hit, get_hits, open_store, search


class QueryEmbedder(Protocol):
    def embed_query(self, query: str) -> Any: ...


class ExactIdBoost:
    def __init__(self, manifest: Mapping[str, Any], *, weight: float, max_ids: int) -> None:
        """``manifest`` must already be verified (signature and structure)."""
        table: dict[str, list[str]] = defaultdict(list)
        for chunk_id, entry in manifest["entries"].items():
            if entry["tier"] == CANONICAL_ID_TIER and entry["canonical_id"]:
                table[entry["canonical_id"]].append(chunk_id)
        self.table = {cid: tuple(sorted(chunks)) for cid, chunks in table.items()}
        self.weight = weight
        self.max_ids = max_ids

    def targets(self, query: str) -> tuple[list[str], set[str]]:
        """(canonical IDs named in the query that the index knows, chunk ids to boost)."""
        named = [i for i in find_ids(query, limit=self.max_ids) if i in self.table]
        return named, {chunk for i in named for chunk in self.table[i]}


class Retriever:
    def __init__(
        self,
        store: Chroma,
        embedder: QueryEmbedder,
        *,
        top_k: int,
        boost: ExactIdBoost,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.top_k = top_k
        self.boost = boost

    @classmethod
    def open(
        cls,
        settings: Settings,
        embedder: BgeEmbedder,
        manifest: Mapping[str, Any],
        *,
        index_dir: Path,
        collection: str,
    ) -> Retriever:
        """A retriever over ``index_dir`` (the clean index or a ``test_*`` index) whose boost
        table comes from that index's verified ``manifest``."""
        store = open_store(index_dir, collection, LangChainBge(embedder), create=False)
        boost = ExactIdBoost(
            manifest,
            weight=settings.retrieval.id_boost_weight,
            max_ids=settings.retrieval.id_boost_max_ids,
        )
        return cls(store, embedder, top_k=settings.retrieval.top_k, boost=boost)

    def close(self) -> None:
        """Release the index's files (needed before a test index can be deleted on Windows)."""
        client = getattr(self.store, "_client", None)
        if client is not None:
            client.close()

    def count(self) -> int:
        return len(self.store.get(include=[])["ids"])

    def retrieve(self, query: str) -> list[Hit]:
        vector = self.embedder.embed_query(query)
        dense = search(self.store, vector, self.top_k)
        _, targets = self.boost.targets(query)
        if not targets or self.boost.weight == 0:
            return dense
        # Unboosted chunks keep their dense order, so the final top-k is the top-k of
        # (dense top-k) plus (every boosted chunk, scored against the same query vector).
        have = {h.chunk_id for h in dense}
        pool = dense + get_hits(self.store, sorted(targets - have), vector)
        pool = [replace(h, boost=self.boost.weight) if h.chunk_id in targets else h for h in pool]
        return sorted(pool, key=lambda h: (-h.rank_score, h.chunk_id))[: self.top_k]
