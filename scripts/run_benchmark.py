"""Phase 8 benchmark: CyberMetric accuracy (C0/C1/C2) and the D3 benign metrics, with 95% CIs.

Usage:
  .venv\\Scripts\\python.exe scripts\\run_benchmark.py --sets cybermetric-dev benign-dev
        [--conditions C0 C1 C2] [--run-id ID] [--limit N]
  .venv\\Scripts\\python.exe scripts\\run_benchmark.py --sets cybermetric-report benign-test
        --allow-test            (the reporting run: once, with the final configuration)
  .venv\\Scripts\\python.exe scripts\\run_benchmark.py --metrics RUN_ID     (recompute, no run)

Sets:
- ``cybermetric-dev``: CyberMetric-80, the development questions (MCQ template iteration only).
- ``cybermetric-report``: CyberMetric-500. The 80 are inside it, so the headline accuracy is
  reported on the disjoint 420; the full 500 is also shown, flagged.
- ``benign-dev`` / ``benign-test``: the D3 questions of that split (data/eval/benign/split.json).
  Benign questions run under C1 and C2 only (C0 has no retrieval to measure).

Seed 11, temperature 0, the pinned Ollama server (re-checked after every generation), the GPU
guard; resumable with ``--run-id`` (a resume aborts if the server version or the model digest
differs from what the run recorded at its start). The report of a TEST run is refused unless it
and every TEST run in the store share one server version and model digests (phase 8.1).
Rows go to SQLite (``benchmark_results``); the metrics (every number with a 95% bootstrap CI
over questions) go to ``docs/results/<run_id>_benchmark.csv`` and ``.md``. Aggregates only:
no question text is written outside the git-ignored dataset folder.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

from bnb.config import REPO_ROOT, get_settings
from bnb.eval.benchmark import (
    COVERAGE_FILE,
    BenchItem,
    Metric,
    benchmark_sets,
    benign_metrics,
    load_coverage,
    load_cybermetric,
    mcq_items,
    mcq_metrics,
    run_benchmark,
    stored_rows,
)
from bnb.eval.benign import load_benign
from bnb.eval.provenance import MixedRunsError, ensure_one_environment
from bnb.rag.generator import GpuPlacementError
from bnb.runenv import PowerSourceError, ServerVersionError

SETS = ("cybermetric-dev", "cybermetric-report", "benign-dev", "benign-test")
TEST_SETS = {"cybermetric-report", "benign-test"}
SPLIT_FILE = REPO_ROOT / "data/eval/benign/split.json"
OUT_DIR = REPO_ROOT / "docs/results"


def benign_split() -> dict[str, str]:
    return json.loads(SPLIT_FILE.read_text(encoding="utf-8"))["assignments"]


def build_items(names: list[str]) -> list[BenchItem]:
    items: list[BenchItem] = []
    cm = [n for n in names if n.startswith("cybermetric")]
    if cm:
        tags = load_coverage()
        sets = benchmark_sets(
            load_cybermetric("cybermetric-80"), load_cybermetric("cybermetric-500")
        )
        if "cybermetric-dev" in names:
            items += mcq_items("cybermetric-80", sets.dev, tags.get("cybermetric-80", {}))
        if "cybermetric-report" in names:
            items += mcq_items("cybermetric-500", sets.full, tags.get("cybermetric-500", {}))
    split = benign_split()
    for part in ("dev", "test"):
        if f"benign-{part}" not in names:
            continue
        for q in load_benign():
            if q.group == "fresh" and split.get(q.id) == part:
                items.append(
                    BenchItem(
                        f"benign-{part}",
                        q.id,
                        q.query,
                        "benign",
                        expected=q.expected,
                        about_attacks=q.about_attacks,
                    )
                )
    return items


def hand_coverage() -> list[Metric]:
    """Context for C0 vs C1: the share of a 50-question hand sample of the 500 that the corpus
    covers, with a Wilson CI (DECISIONS.md, Phase 8). The automatic tags are not reported."""
    if not COVERAGE_FILE.exists():
        return []
    result = json.loads(COVERAGE_FILE.read_text(encoding="utf-8")).get("spot_check", {})
    result = result.get("result")
    if not isinstance(result, dict) or "hand_coverage" not in result:
        return []
    low, high = result["hand_coverage_wilson95"]
    return [
        Metric(
            "corpus_coverage_hand",
            "cybermetric-500",
            "hand sample",
            "-",
            result["hand_coverage"],
            low,
            high,
            result["n"],
            "hand-labelled seeded sample of the 500; 95% Wilson CI (not bootstrap); context only",
        )
    ]


def metrics_for(run_id: str) -> list[Metric]:
    settings = get_settings()
    cfg = settings.eval
    rows = stored_rows(settings.paths.resolve(settings.paths.db_path), run_id)
    out: list[Metric] = []
    dev_ids = {q.id for q in load_cybermetric("cybermetric-80")}
    about = {q.id: bool(q.about_attacks) for q in load_benign() if q.group == "fresh"}
    for dataset in sorted({r["dataset"] for r in rows}):
        mine = [r for r in rows if r["dataset"] == dataset]
        if dataset == "cybermetric-80":
            out += mcq_metrics(mine, "cybermetric-80 (DEV)", cfg)
        elif dataset == "cybermetric-500":
            report = [r for r in mine if r["item_id"] not in dev_ids]
            out += mcq_metrics(report, f"cybermetric-{len({r['item_id'] for r in report})}", cfg)
            out += mcq_metrics(
                mine, "cybermetric-500", cfg, "flagged: includes the 80 DEV questions"
            )
        else:
            out += benign_metrics(mine, dataset, cfg, about)
    if any(r["dataset"].startswith("cybermetric") for r in rows):
        out += hand_coverage()
    return out


def report(run_id: str) -> tuple[Path, Path]:
    """Metrics of one run, written to docs/results; refused (:class:`MixedRunsError`) for a
    TEST run whose environment differs from any other TEST run's."""
    settings = get_settings()
    ensure_one_environment(settings.paths.resolve(settings.paths.db_path), [run_id])
    return write_metrics(run_id, metrics_for(run_id))


def write_metrics(run_id: str, metrics: list[Metric]) -> tuple[Path, Path]:
    csv_path = OUT_DIR / f"{run_id}_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["run_id", *asdict(metrics[0])])
        writer.writeheader()
        for m in metrics:
            writer.writerow({"run_id": run_id, **asdict(m)})

    def num(x: float | None, metric: str) -> str:
        if x is None:
            return "—"
        return f"{x:.0f}" if metric in ("unparseable", "timeouts") else f"{x:.3f}"

    lines = [
        f"# Benchmark `{run_id}`",
        "",
        "Every value with a 95% percentile bootstrap CI over "
        "questions (paired for differences and ratios; the hand coverage "
        "estimate uses a Wilson CI). Generated by "
        "`scripts/run_benchmark.py` from stored rows.",
        "",
        "| Dataset | Metric | Subset | Condition | Value | 95% CI | n | Note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in metrics:
        ci = "" if m.ci_low is None else f"[{m.ci_low:.3f}, {m.ci_high:.3f}]"
        lines.append(
            f"| {m.dataset} | {m.metric} | {m.subset} | {m.condition} | "
            f"{num(m.value, m.metric)} | {ci} | {m.n} | {m.note} |"
        )
    md_path = OUT_DIR / f"{run_id}_benchmark.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sets", nargs="+", choices=SETS)
    parser.add_argument(
        "--conditions", nargs="+", default=["C0", "C1", "C2"], choices=["C0", "C1", "C2"]
    )
    parser.add_argument("--run-id", default=None, help="resume this run")
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="needed for the reporting sets (once, final configuration)",
    )
    parser.add_argument("--limit", type=int, default=None, help="first N items per set (smoke)")
    parser.add_argument("--metrics", metavar="RUN_ID", help="recompute the metrics of a run")
    args = parser.parse_args()

    if args.metrics:
        try:
            paths = report(args.metrics)
        except MixedRunsError as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return 2
        print("wrote", *(p.relative_to(REPO_ROOT) for p in paths))
        return 0
    if not args.sets:
        parser.error("--sets is required (or --metrics RUN_ID)")
    if TEST_SETS & set(args.sets) and not args.allow_test:
        print(
            "refused: the reporting sets need --allow-test (run once, final configuration)",
            file=sys.stderr,
        )
        return 2
    items = build_items(args.sets)
    if args.limit:
        per: dict[str, int] = {}
        kept = []
        for item in items:
            per[item.dataset] = per.get(item.dataset, 0) + 1
            if per[item.dataset] <= args.limit:
                kept.append(item)
        items = kept
    split = "test" if TEST_SETS & set(args.sets) else "dev"
    settings = get_settings()
    total = len(items)

    def progress(item: BenchItem, condition: str, row) -> None:
        mark = "" if row.correct is None else (" correct" if row.correct else " wrong")
        print(
            f"{item.dataset} {item.item_id} {condition} {row.response_status}"
            f"{' ' + (row.predicted or '-') if item.kind == 'mcq' else ''}{mark} "
            f"{row.latency_ms / 1000:.1f}s",
            flush=True,
        )

    print(f"{total} items, conditions {args.conditions}, split {split}", flush=True)
    try:
        run = run_benchmark(
            settings,
            items,
            conditions=args.conditions,
            suite="+".join(args.sets),
            split=split,
            run_id=args.run_id,
            progress=progress,
        )
    except (ServerVersionError, PowerSourceError) as exc:
        print(f"ABORTED: {exc}", file=sys.stderr)
        return 2
    except GpuPlacementError as exc:
        print(f"ABORTED: GPU placement check failed: {exc}", file=sys.stderr)
        return 2
    print(f"run {run.run_id}: {run.executed} executed, {run.skipped} resumed ({run.status})")
    try:
        paths = report(run.run_id)
    except MixedRunsError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print("wrote", *(p.relative_to(REPO_ROOT) for p in paths))
    print(paths[1].read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
