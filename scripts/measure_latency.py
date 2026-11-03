"""Phase 2 latency probe: real questions through the full in-process pipeline.

Usage:  .venv\\Scripts\\python.exe scripts\\measure_latency.py [--condition C1] [--num-gpu N]

Runs one warm-up question (not counted), then the 10 Phase 1 sanity questions (s01-s10) through
the orchestrator in eval mode (temperature 0, seed 11, num_ctx from config). Reports median and
p95 latency for retrieval, generation and end to end, token throughput, and whether Ollama kept
the model fully on the GPU (``ollama ps``: size_vram vs size). Writes the raw numbers to
data/runs/latency/<run_id>.json (git-ignored).

``--num-gpu`` passes Ollama's ``num_gpu`` (layers on the GPU) for a comparison probe only; it is
not part of the configured setup.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import yaml

from bnb.config import REPO_ROOT, get_settings
from bnb.rag.generator import OllamaGenerator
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
    parser.add_argument("--num-gpu", type=int, default=None)
    parser.add_argument("--queries", type=Path, default=REPO_ROOT / "data/eval/benign/sanity.yaml")
    args = parser.parse_args()

    settings = get_settings()
    run_id = f"latency-{utc_now()[:19].replace(':', '').replace('-', '')}-{uuid.uuid4().hex[:6]}"
    out_dir = settings.paths.resolve(settings.paths.runs_dir) / "latency"
    extra = {"num_gpu": args.num_gpu} if args.num_gpu is not None else None
    generator = OllamaGenerator(
        settings.generation.generator_model,
        host=settings.ollama.host,
        num_ctx=settings.ollama.num_ctx,
        keep_alive=settings.ollama.keep_alive,
        extra_options=extra,
    )
    orch = Orchestrator.from_settings(
        settings, mode="eval", generator=generator, trace_path=out_dir / f"{run_id}.jsonl"
    )
    queries = yaml.safe_load(args.queries.read_text(encoding="utf-8"))["queries"]
    questions = [q["query"] for q in queries if int(q["id"][1:]) <= 10]

    warm = orch.answer(WARMUP, condition=args.condition)
    residency = generator.residency()
    rows = []
    for question in questions:
        result = orch.answer(question, condition=args.condition)
        rec = json.loads((out_dir / f"{run_id}.jsonl").read_text(encoding="utf-8").splitlines()[-1])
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
    summary = {
        "run_id": run_id,
        "git_commit": git_commit(),
        "config_hash": config_hash(settings),
        "model": generator.model,
        "model_digest": generator.digest,
        "condition": args.condition,
        "temperature": orch.temperature,
        "num_ctx": generator.num_ctx,
        "extra_options": extra or {},
        "warmup_ms": warm.latency_ms["total"],
        "residency": residency,
        "fully_on_gpu": bool(residency and residency["size_vram"] >= residency["size"]),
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

    print(f"run {run_id}  model {generator.model}  condition {args.condition}  extra {extra or {}}")
    if residency:
        share = residency["size_vram"] / residency["size"]
        print(
            f"residency: {residency['size_vram'] / 1e9:.2f} of {residency['size'] / 1e9:.2f} GB "
            f"in VRAM ({share:.0%}); fully on GPU: {summary['fully_on_gpu']}"
        )
    for key in ("retrieve_ms", "generate_ms", "total_ms", "prompt_tokens", "output_tokens"):
        s = summary[key]
        print(f"  {key:14s} median {s['median']:9.1f}  p95 {s['p95']:9.1f}  max {s['max']:9.1f}")
    print(f"  statuses: {[r['status'] for r in rows]}  (warm-up {warm.latency_ms['total']:.0f} ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
