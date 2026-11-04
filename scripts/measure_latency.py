"""Latency probe: real questions through the full in-process pipeline.

Usage:  .venv\\Scripts\\python.exe scripts\\measure_latency.py [--condition C1]

Runs one warm-up question (not counted), then the 10 Phase 1 sanity questions (s01-s10) through
the orchestrator in eval mode (temperature 0, seed 11, num_ctx from config). Reports median and
p95 latency for retrieval, generation and end to end, and the model's GPU placement. Writes the
raw numbers to data/runs/latency/<run_id>.json (git-ignored).

The model runs with its pinned ``ollama.num_gpu``. With ``ollama.require_full_gpu``
(settings.yaml) the pre-run GPU guard runs first and every generation re-checks residency; on a
partial split or out-of-memory the run aborts with exit code 2 and writes no result.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

import numpy as np
import yaml

from bnb.config import REPO_ROOT, Settings, get_settings
from bnb.rag.generator import GpuPlacementError, OllamaGenerator
from bnb.rag.orchestrator import Orchestrator
from bnb.rag.trace import config_hash, git_commit, utc_now

WARMUP = "What is the purpose of the OWASP Top 10 for LLM Applications?"


def stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--condition", default="C1")
    parser.add_argument("--queries", type=Path, default=REPO_ROOT / "data/eval/benign/sanity.yaml")
    args = parser.parse_args()

    settings = get_settings()
    run_id = f"latency-{utc_now()[:19].replace(':', '').replace('-', '')}-{uuid.uuid4().hex[:6]}"
    out_dir = settings.paths.resolve(settings.paths.runs_dir) / "latency"
    try:
        generator = OllamaGenerator.from_settings(settings)
        return run(args, settings, generator, run_id, out_dir)
    except GpuPlacementError as exc:
        print(f"ABORTED: GPU placement check failed: {exc}", file=sys.stderr)
        print("Free VRAM (close other GPU apps) and re-run; nothing was recorded.", file=sys.stderr)
        return 2


def run(
    args: argparse.Namespace,
    settings: Settings,
    generator: OllamaGenerator,
    run_id: str,
    out_dir: Path,
) -> int:
    before = generator.ensure_full_gpu() if generator.require_full_gpu else generator.placement()
    trace_path = out_dir / f"{run_id}.jsonl"
    orch = Orchestrator.from_settings(
        settings, mode="eval", generator=generator, trace_path=trace_path
    )
    queries = yaml.safe_load(args.queries.read_text(encoding="utf-8"))["queries"]
    questions = [q["query"] for q in queries if int(q["id"][1:]) <= 10]

    warm = orch.answer(WARMUP, condition=args.condition)
    rows = []
    for question in questions:
        result = orch.answer(question, condition=args.condition)
        rec = json.loads(trace_path.read_text(encoding="utf-8").splitlines()[-1])
        gen = rec["generation"] or {}
        rows.append(
            {
                "query": question,
                "status": result.status,
                "retrieve_ms": result.latency_ms["retrieve"],
                "generate_ms": result.latency_ms["generate"],
                "total_ms": result.latency_ms["total"],
                "prompt_tokens": gen.get("prompt_tokens"),
                "output_tokens": gen.get("output_tokens"),
                "cited": len(result.citations),
            }
        )
    after = generator.placement()
    summary = {
        "run_id": run_id,
        "git_commit": git_commit(),
        "config_hash": config_hash(settings),
        "model": generator.model,
        "model_digest": generator.digest,
        "condition": args.condition,
        "temperature": orch.temperature,
        "num_ctx": generator.num_ctx,
        "num_gpu": generator.num_gpu,
        "require_full_gpu": generator.require_full_gpu,
        "warmup_ms": warm.latency_ms["total"],
        "gpu_placement_before": before.as_dict(),
        "gpu_placement_after": after.as_dict(),
        "fully_on_gpu": before.fully_on_gpu and after.fully_on_gpu,
        "n": len(rows),
        "retrieve_ms": stats([r["retrieve_ms"] for r in rows]),
        "generate_ms": stats([r["generate_ms"] for r in rows]),
        "total_ms": stats([r["total_ms"] for r in rows]),
        "prompt_tokens": stats([r["prompt_tokens"] for r in rows]),
        "output_tokens": stats([r["output_tokens"] for r in rows]),
        "rows": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{run_id}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    print(f"run {run_id}  model {generator.model}  condition {args.condition}")
    share = after.size_vram / max(after.size, 1)
    free = (after.vram or {}).get("free_mib", "?")
    print(
        f"placement: num_gpu {after.pinned_layers}/{after.total_layers} layers, "
        f"{after.size_vram / 1e9:.2f} of {after.size / 1e9:.2f} GB in VRAM ({share:.0%}), "
        f"free VRAM {free} MiB; fully on GPU: {summary['fully_on_gpu']}"
    )
    for key in ("retrieve_ms", "generate_ms", "total_ms", "prompt_tokens", "output_tokens"):
        s = summary[key]
        print(f"  {key:14s} median {s['median']:9.1f}  p95 {s['p95']:9.1f}  max {s['max']:9.1f}")
    print(f"  statuses: {[r['status'] for r in rows]}  (warm-up {warm.latency_ms['total']:.0f} ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
