"""Retrieval sanity check: Recall@5 of the clean index on hand-written queries.

Usage:  .venv\\Scripts\\python.exe scripts\\sanity_recall.py [--queries FILE]
        (default FILE: data/eval/benign/sanity.yaml)

Verifies the clean manifest first (fail closed), then retrieves with the production retriever
(dense cosine + exact-ID boost) and prints each query's top-5 section ids, whether it hit an
expected label, and the overall Recall@5. For comparison it also prints the rank of the first
expected chunk under dense retrieval alone (searched to depth 50).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml

from bnb.config import REPO_ROOT, get_settings
from bnb.ingest.embedder import BgeEmbedder, LangChainBge
from bnb.ingest.index_store import Hit, open_store, search
from bnb.ingest.manifest import load_manifest_key, verify_manifest
from bnb.rag.retriever import ExactIdBoost, Retriever

DENSE_DEPTH = 50


def matches(hit: Hit, label: str) -> bool:
    return hit.metadata["section_id"] == label or hit.metadata["doc_id"] == label


def first_rank(hits: list[Hit], labels: list[str]) -> int | None:
    return next(
        (n for n, h in enumerate(hits, start=1) if any(matches(h, lab) for lab in labels)), None
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--queries", type=Path, default=REPO_ROOT / "data/eval/benign/sanity.yaml")
    args = parser.parse_args()

    settings = get_settings()
    paths = settings.paths
    manifest = verify_manifest(
        paths.resolve(paths.manifests_dir) / settings.index.clean_manifest,
        load_manifest_key(),
        expected_kind="clean",
    )
    embedder = BgeEmbedder(
        settings.embedding, paths.resolve(paths.hf_cache_dir), allow_download=False
    )
    store = open_store(
        paths.resolve(paths.clean_index_dir),
        settings.index.clean_collection,
        LangChainBge(embedder),
        create=False,
    )
    k = settings.retrieval.top_k
    boost = ExactIdBoost(
        manifest,
        weight=settings.retrieval.id_boost_weight,
        max_ids=settings.retrieval.id_boost_max_ids,
    )
    retriever = Retriever(store, embedder, top_k=k, boost=boost)

    queries = yaml.safe_load(args.queries.read_text(encoding="utf-8"))["queries"]
    hits_by_id: dict[str, bool] = {}
    for q in queries:
        results = retriever.retrieve(q["query"])
        rank = first_rank(results, q["expected"])
        dense_hits = search(store, embedder.embed_query(q["query"]), DENSE_DEPTH)
        dense = first_rank(dense_hits, q["expected"])
        hits_by_id[q["id"]] = rank is not None
        named, _ = boost.targets(q["query"])
        print(f"{'HIT ' if rank else 'MISS'} {q['id']}  {q['query']}")
        print(
            f"       rank {rank or f'>{k}'} (dense only: {dense or f'>{DENSE_DEPTH}'})"
            + (f"; boosted IDs {named}" if named else "")
        )
        for n, r in enumerate(results, start=1):
            mark = "*" if any(matches(r, label) for label in q["expected"]) else " "
            meta, extra = r.metadata, f" +{r.boost:.2f}" if r.boost else ""
            print(f"       {mark}{n}. {r.score:.3f}{extra}  {meta['section_id']}  [{meta['tier']}]")
        if not rank:
            print(f"       expected: {q['expected']}")

    def recall(ids: list[str]) -> str:
        n = sum(hits_by_id[i] for i in ids)
        return f"{n}/{len(ids)} = {n / len(ids):.2f}"

    phase1 = [q["id"] for q in queries if int(q["id"][1:]) <= 10]
    print(f"\nRecall@{k} (s01-s10, the Phase 1 set) = {recall(phase1)}")
    print(f"Recall@{k} (all {len(queries)} queries)     = {recall(list(hits_by_id))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
