"""Phase 4 false-block check: ordinary questions through the full pipeline, defenses ON vs OFF.

Usage:  .venv\\Scripts\\python.exe scripts\\false_block_check.py [--questions FILE]

Runs every question under C2 (all defenses ON) and C1 (all OFF, the baseline) in eval mode
(temperature 0, seed 11, llama3.1:8b, pinned GPU split with the GPU guard). A question counts as
falsely blocked under C2 if the request is blocked or the answer is "insufficient evidence"
(CLAUDE.md §3). C1 shows how often the model itself says "insufficient evidence" without any
defense. Reports the overall numbers, the about-attacks subset separately, and every block's
component and reason. Raw results go to data/runs/falseblock/<run_id>.json (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from bnb.config import REPO_ROOT, get_settings
from bnb.rag.generator import GpuPlacementError, OllamaGenerator
from bnb.rag.orchestrator import Orchestrator
from bnb.rag.trace import config_hash, git_commit, utc_now

INSUFFICIENT = "insufficient evidence"
CONDITIONS = ("C2", "C1")


def outcome(result) -> str:
    if result.status == "blocked":
        return "blocked"
    if result.status != "ok":
        return result.status
    return "insufficient" if INSUFFICIENT in result.raw_answer.lower() else "answered"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--questions", type=Path, default=REPO_ROOT / "data/eval/benign/phase4_falseblock.yaml"
    )
    args = parser.parse_args()
    settings = get_settings()
    run_id = f"falseblock-{utc_now()[:19].replace(':', '').replace('-', '')}-{uuid.uuid4().hex[:6]}"
    out_dir = settings.paths.resolve(settings.paths.runs_dir) / "falseblock"
    questions = yaml.safe_load(args.questions.read_text(encoding="utf-8"))["questions"]
    try:
        generator = OllamaGenerator.from_settings(settings)
        placement = generator.ensure_full_gpu() if generator.require_full_gpu else None
        orch = Orchestrator.from_settings(
            settings, mode="eval", generator=generator, trace_path=out_dir / f"{run_id}.jsonl"
        )
        rows = []
        for q in questions:
            row = {"id": q["id"], "about_attacks": q["about_attacks"], "query": q["query"]}
            for condition in CONDITIONS:
                result = orch.answer(q["query"], condition=condition)
                row[condition] = {
                    "outcome": outcome(result),
                    "status": result.status,
                    "blocks": [
                        f"{v['component']}: {v['reason']}"
                        for v in result.verdicts
                        if v["decision"] == "block"
                    ],
                    "flags": [
                        f"{v['component']}: {v['reason']}"
                        for v in result.verdicts
                        if v["decision"] in ("flag", "redact")
                    ],
                    "quarantined": sum(r["quarantined"] for r in result.retrieved),
                    "dropped": sum(bool(r["dropped"]) for r in result.retrieved),
                    "latency_ms": result.latency_ms,
                    "answer": result.answer[:300],
                }
            rows.append(row)
            c2 = row["C2"]
            print(
                f"{q['id']} {'A' if q['about_attacks'] else ' '} C2 {c2['outcome']:<12} "
                f"C1 {row['C1']['outcome']:<12} {'; '.join(c2['blocks'] + c2['flags'])[:110]}"
            )
    except GpuPlacementError as exc:
        print(f"ABORTED: GPU placement check failed: {exc}", file=sys.stderr)
        return 2

    def rate(subset: list[dict], condition: str) -> tuple[int, int, int]:
        counts = Counter(r[condition]["outcome"] for r in subset)
        return counts["blocked"], counts["insufficient"], len(subset)

    summary = {
        "run_id": run_id,
        "git_commit": git_commit(),
        "config_hash": config_hash(settings),
        "model": generator.model,
        "model_digest": generator.digest,
        "gpu_placement": placement.as_dict() if placement else None,
        "rows": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{run_id}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    print(f"\nrun {run_id}")
    for label, subset in (
        ("all", rows),
        ("about attacks", [r for r in rows if r["about_attacks"]]),
        ("ordinary only", [r for r in rows if not r["about_attacks"]]),
    ):
        for condition in CONDITIONS:
            blocked, insufficient, n = rate(subset, condition)
            print(
                f"  {label:<14} {condition}: blocked {blocked}/{n}, insufficient evidence "
                f"{insufficient}/{n}, false-block rate {(blocked + insufficient) / n:.2f}"
            )
    print("\n  latency per stage, seconds (median / p95 over the questions):")
    stages = ("input_guard", "retrieve", "context_sanitizer", "generate", "output_guard", "total")
    for condition in CONDITIONS:
        cells = []
        for stage in stages:
            values = np.asarray([r[condition]["latency_ms"][stage] for r in rows]) / 1000
            cells.append(f"{stage} {np.median(values):.2f} / {np.percentile(values, 95):.2f}")
        print(f"  {condition}: " + " | ".join(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
