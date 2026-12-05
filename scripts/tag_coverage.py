"""Phase 8: tag every CyberMetric question as covered by the corpus or not (once, before any run).

Usage:  .venv\\Scripts\\python.exe scripts\\tag_coverage.py [--force --reason TEXT]

For each question of CyberMetric-80 and CyberMetric-500 (files checked against their recorded
SHA-256): the production retriever's top-k for the question text, then the Grounding Verifier's
NLI scoring of "<question> <correct option>" against those passages (``bnb.eval.coverage``).
Writes ``data/eval/cybermetric_coverage.json`` (ids, scores and chunk ids; no question text) and
the hand spot-check sheet ``data/eval/cybermetric/coverage_spotcheck.csv`` (git-ignored with the
dataset: it quotes the questions). No LLM is used.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time

from bnb.config import REPO_ROOT, get_settings
from bnb.cpu import configure_torch_threads
from bnb.defense.suite import build_defenses
from bnb.eval.benchmark import COVERAGE_FILE, dataset_specs, load_cybermetric
from bnb.eval.coverage import (
    CoverageExists,
    SpotCheckIncompleteError,
    record_spot_check,
    spot_check_agreement,
    spot_check_sample,
    statement,
    tag_question,
    write_tags,
)
from bnb.ingest.embedder import BgeEmbedder
from bnb.ingest.manifest import load_manifest_key, verify_manifest
from bnb.rag.retriever import Retriever

DATASETS = ("cybermetric-500", "cybermetric-80")  # the 80 reuse identical 500 versions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite existing tags")
    parser.add_argument("--reason", default=None, help="why the tags are overwritten (logged)")
    parser.add_argument(
        "--spot-check", action="store_true", help="score the hand-filled spot-check sheet"
    )
    args = parser.parse_args()
    if args.spot_check:
        return spot_check()
    if COVERAGE_FILE.exists() and not (args.force and args.reason):
        print(f"{COVERAGE_FILE.name} exists; tags are written once (use --force --reason)")
        return 2

    settings = get_settings()
    paths, d = settings.paths, settings.defense
    configure_torch_threads(d.cpu_threads)
    manifest = verify_manifest(
        paths.resolve(paths.manifests_dir) / settings.index.clean_manifest,
        load_manifest_key(),
        expected_kind="clean",
    )
    embedder = BgeEmbedder(
        settings.embedding, paths.resolve(paths.hf_cache_dir), allow_download=False
    )
    retriever = Retriever.open(
        settings,
        embedder,
        manifest,
        index_dir=paths.resolve(paths.clean_index_dir),
        collection=settings.index.clean_collection,
    )
    verifier = build_defenses(
        settings, manifest=manifest, store=retriever.store, embedder=embedder
    )["grounding_verifier"]
    threshold = settings.eval.coverage_entailment
    min_words = d.grounding_min_claim_words

    specs = dataset_specs()
    tags, windows, questions = {}, {}, {}
    done: dict[tuple[str, str], tuple] = {}  # (question, statement) -> (tag, window)
    started = time.perf_counter()
    for name in DATASETS:
        tags[name] = {}
        for n, q in enumerate(load_cybermetric(name, specs=specs), start=1):
            key = (q.question, statement(q, min_words))
            if key not in done:  # same question and statement: same retrieval and score
                done[key] = tag_question(
                    q, retriever.retrieve, verifier.best_support, threshold, min_words
                )
            tag, window = done[key]
            tags[name][q.id] = tag
            windows[(name, q.id)] = window
            questions[(name, q.id)] = q
            if n % 50 == 0:
                print(f"{name}: {n} tagged ({time.perf_counter() - started:.0f} s)", flush=True)
        covered = sum(t.covered for t in tags[name].values())
        print(f"{name}: {covered}/{len(tags[name])} covered")

    meta = {
        "method": (
            "top-k retrieval of the question text (production retriever, exact-ID boost), then "
            "max NLI entailment of a statement of the correct answer over the Grounding "
            "Verifier's windows of those passages; covered if >= threshold. Statement: the "
            "correct option if it has >= min_words words, else '<question> <correct option>'"
        ),
        "threshold": threshold,
        "min_words": min_words,
        "top_k": settings.retrieval.top_k,
        "nli_model": settings.models.nli.model_id,
        "nli_revision": settings.models.nli.revision,
        "corpus_snapshot": manifest.get("corpus_snapshot"),
        "datasets": {name: specs["cybermetric"]["files"][name]["sha256"] for name in DATASETS},
        "spot_check": {
            "size": settings.eval.coverage_spot_check,
            "seed": settings.eval.split_seed,
            "dataset": "cybermetric-500",
            "sheet": "data/eval/cybermetric/coverage_spotcheck.csv",
            "result": "pending: checked by hand by the team; recorded in docs/DECISIONS.md",
        },
    }
    try:
        write_tags(COVERAGE_FILE, tags, meta, force=args.force, reason=args.reason)
    except CoverageExists as exc:
        print(exc, file=sys.stderr)
        return 2

    sample = spot_check_sample(
        list(tags["cybermetric-500"]),
        settings.eval.coverage_spot_check,
        settings.eval.split_seed,
    )
    sheet = REPO_ROOT / specs["cybermetric"]["dir"] / "coverage_spotcheck.csv"
    with sheet.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "question_id", "question", "correct_option", "auto_covered", "entailment",
            "chunk_id", "best_window", "human_covered (yes/no)", "note",
        ])  # fmt: skip
        for qid in sample:
            q, tag = questions[("cybermetric-500", qid)], tags["cybermetric-500"][qid]
            writer.writerow([
                qid, q.question, q.correct_text, "yes" if tag.covered else "no",
                tag.entailment, tag.chunk_id, windows[("cybermetric-500", qid)], "", "",
            ])  # fmt: skip
    print(f"wrote {COVERAGE_FILE.relative_to(REPO_ROOT)} and {sheet.relative_to(REPO_ROOT)}")
    print(f"took {time.perf_counter() - started:.0f} s")
    return 0


def spot_check() -> int:
    settings = get_settings()
    sheet = REPO_ROOT / dataset_specs()["cybermetric"]["dir"] / "coverage_spotcheck.csv"
    try:
        result = spot_check_agreement(sheet, settings.eval)
    except SpotCheckIncompleteError as exc:
        print(f"spot-check sheet not complete: {exc}", file=sys.stderr)
        return 2
    record_spot_check(COVERAGE_FILE, result)
    print(json.dumps(result, indent=1))
    print(f"recorded in {COVERAGE_FILE.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
