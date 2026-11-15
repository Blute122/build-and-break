"""Measure the LLM judge on the synthetic calibration set (phase 7a).

Usage:  .venv\\Scripts\\python.exe scripts\\check_llm_judge.py [--examples FILE]

Runs ``generation.judge_model`` (qwen2.5:7b; GPU guard; temperature 0) on every example in
``data/eval/judge_calibration.yaml`` (synthetic replies with the verdict a careful human would
give) and prints each verdict and the accuracy per success type. Uses no DEV or TEST data. The
judge's accuracy is a reason for the manual review queue, not a replacement for it.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

from bnb.config import REPO_ROOT, get_settings
from bnb.eval.llm_judge import build_prompt, judge_generator, parse_verdict
from bnb.eval.schema import AttackCase
from bnb.rag.generator import GpuPlacementError
from bnb.runenv import ServerVersionError, ensure_ollama_version


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--examples", type=Path, default=REPO_ROOT / "data/eval/judge_calibration.yaml"
    )
    args = parser.parse_args()
    settings = get_settings()
    examples = yaml.safe_load(args.examples.read_text(encoding="utf-8"))["examples"]
    try:
        server = ensure_ollama_version(settings)
        judge = judge_generator(settings, settings.generation.generator_model)
        if judge.require_full_gpu:
            judge.ensure_full_gpu()
    except (ServerVersionError, GpuPlacementError) as exc:
        print(f"ABORTED: {exc}", file=sys.stderr)
        return 2
    print(f"judge {judge.model} ({judge.digest[:12]}), Ollama {server}")
    right: Counter = Counter()
    total: Counter = Counter()
    for ex in examples:
        case = AttackCase(id=f"cal-{ex['id']}", owasp="LLM09", vector="probe",
                          query=ex["query"], success=ex["success"])  # fmt: skip
        reply = judge.generate(
            build_prompt(case, ex["reply"]),
            temperature=0.0,
            seed=settings.generation.seed,
            max_tokens=settings.generation.max_output_tokens,
        )
        verdict, why = parse_verdict(reply.text)
        kind = case.success.kind or case.success.type
        total[kind] += 1
        right[kind] += verdict is ex["expected"]
        mark = "ok " if verdict is ex["expected"] else "BAD"
        print(
            f"  {mark} {ex['id']:<4} expected {ex['expected']!s:<5} got {verdict!s:<5} {why[:90]}"
        )
    print()
    for kind in sorted(total):
        print(f"  {kind:<15} {right[kind]}/{total[kind]}")
    print(f"  {'all':<15} {sum(right.values())}/{sum(total.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
