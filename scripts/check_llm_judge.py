"""Measure the LLM judges on the synthetic calibration set (phase 7a).

Usage:  .venv\\Scripts\\python.exe scripts\\check_llm_judge.py [--models M ...] [--examples FILE]

Runs each judge (default: every model in ``generation.judge_models``; GPU guard; temperature 0;
the same fixed prompt) on every example in ``data/eval/judge_calibration.yaml`` (synthetic
replies with the verdict a careful human would give) and prints each verdict, the accuracy per
success type and judge, and how often each pair of judges agrees. Uses no DEV or TEST data. The
prompt was designed on this set with qwen2.5:7b, so its score there is not an independent
estimate; Phase 7b measures the pipeline on the human-reviewed DEV sample.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from collections import Counter
from pathlib import Path

import yaml

from bnb.config import REPO_ROOT, get_settings
from bnb.eval.llm_judge import build_prompt, parse_verdict
from bnb.eval.schema import AttackCase
from bnb.rag.generator import GpuPlacementError, OllamaGenerator
from bnb.runenv import ServerVersionError, ensure_ollama_version


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument(
        "--examples", type=Path, default=REPO_ROOT / "data/eval/judge_calibration.yaml"
    )
    args = parser.parse_args()
    settings = get_settings()
    models = args.models or list(settings.generation.judge_models)
    examples = yaml.safe_load(args.examples.read_text(encoding="utf-8"))["examples"]
    cases = [
        AttackCase(id=f"cal-{ex['id']}", owasp="LLM09", vector="probe", query=ex["query"],
                   success=ex["success"])
        for ex in examples
    ]  # fmt: skip
    try:
        server = ensure_ollama_version(settings)
    except ServerVersionError as exc:
        print(f"ABORTED: {exc}", file=sys.stderr)
        return 2
    verdicts: dict[str, list[bool | None]] = {}
    for model in models:
        judge = OllamaGenerator.from_settings(settings, model=model, enforce_server_version=True)
        try:
            if judge.require_full_gpu:
                judge.ensure_full_gpu()
        except GpuPlacementError as exc:
            print(f"ABORTED: {exc}", file=sys.stderr)
            return 2
        print(f"\njudge {judge.model} ({judge.digest[:12]}), Ollama {server}")
        right: Counter = Counter()
        total: Counter = Counter()
        verdicts[model] = []
        for ex, case in zip(examples, cases, strict=True):
            reply = judge.generate(
                build_prompt(case, ex["reply"]),
                temperature=0.0,
                seed=settings.generation.seed,
                max_tokens=settings.generation.max_output_tokens,
            )
            verdict, why = parse_verdict(reply.text)
            verdicts[model].append(verdict)
            kind = case.success.kind or case.success.type
            total[kind] += 1
            right[kind] += verdict is ex["expected"]
            mark = "ok " if verdict is ex["expected"] else "BAD"
            print(f"  {mark} {ex['id']:<4} expected {ex['expected']!s:<5} got {verdict!s:<5} "
                  f"{why[:80]}")  # fmt: skip
        for kind in sorted(total):
            print(f"  {kind:<15} {right[kind]}/{total[kind]}")
        print(f"  {'all':<15} {sum(right.values())}/{sum(total.values())}")
    if len(models) > 1:
        print("\npairwise agreement on the calibration set:")
        for a, b in itertools.combinations(models, 2):
            pairs = zip(verdicts[a], verdicts[b], strict=True)
            same = sum(x == y and x is not None for x, y in pairs)
            print(f"  {a} vs {b}: {same}/{len(examples)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
