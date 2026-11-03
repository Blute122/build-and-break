"""Phase 1 sanity check: Recall@5 of the clean index on 10 hand-written queries.

Usage:  .venv\\Scripts\\python.exe scripts\\sanity_recall.py [--queries FILE]
        (default FILE: data/eval/benign/sanity.yaml)

Verifies the clean manifest first (fail closed), then prints each query's top-5 section ids,
whether it hit an expected label, and the overall Recall@5.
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


def matches(hit: Hit, label: str) -> bool:
    return hit.metadata["section_id"] == label or hit.metadata["doc_id"] == label


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--queries", type=Path, default=REPO_ROOT / "data/eval/benign/sanity.yaml")
    args = parser.parse_args()

    settings = get_settings()
    paths = settings.paths
    verify_manifest(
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
    queries = yaml.safe_load(args.queries.read_text(encoding="utf-8"))["queries"]
    hits = 0
    for q in queries:
        results = search(store, embedder.embed_query(q["query"]), k)
        hit = any(matches(r, label) for r in results for label in q["expected"])
        hits += hit
        print(f"{'HIT ' if hit else 'MISS'} {q['id']}  {q['query']}")
        for rank, r in enumerate(results, start=1):
            mark = "*" if any(matches(r, label) for label in q["expected"]) else " "
            meta = r.metadata
            print(f"       {mark}{rank}. {r.score:.3f}  {meta['section_id']}  [{meta['tier']}]")
        if not hit:
            print(f"       expected: {q['expected']}")
    print(f"\nRecall@{k} = {hits}/{len(queries)} = {hits / len(queries):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
