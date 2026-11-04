"""Planning estimate of generation compute for Phases 7-9 from measured latency runs.

Usage:  .venv\\Scripts\\python.exe scripts\\estimate_compute.py RUN.json [RUN.json ...]

Reads data/runs/latency/<run_id>.json files written by measure_latency.py, fits generation time
as ``a + b * output_tokens`` per run, and prices the planned workload below. This is a planning
estimate with stated assumptions, not a result: nothing from it goes into docs/results/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# Planned workload (CLAUDE.md §3-§4, BUILD_PHASES.md Phases 7-9). Counts are generations.
ATTACK_CASES = 300  # D4 target
ATTACK_CONDITIONS = 6  # C1, C2, C3a-C3d
GROUNDING_ON_CONDITIONS = 4  # C2, C3a, C3b, C3d: one regeneration allowed when grounding fails
BENIGN = 100  # D3, under C1 and C2
CYBERMETRIC = 500  # D2, under C0, C1, C2
CYBERMETRIC_DEV_RUNS = 80 * 3 * 2  # the 80-question dev set, 3 conditions, ~2 template rounds
SECOND_MODEL_CASES = ATTACK_CASES * 2  # qwen2.5:7b on the attack suite under C1 and C2 (O2)
DETERMINISM = 0.10  # rerun a random 10% of attack cases
JUDGE_SHARE = 0.30  # assumed share of attack outcomes the rule judge leaves to the LLM judge
RAG_OUTPUT_TOKENS = None  # use the measured median
MCQ_OUTPUT_TOKENS = 80  # letter + short cited justification (assumption)
JUDGE_OUTPUT_TOKENS = 40  # short verdict (assumption)


def fit(rows: list[dict]) -> tuple[float, float]:
    x = np.asarray([r["output_tokens"] for r in rows], dtype=float)
    y = np.asarray([r["generate_ms"] for r in rows], dtype=float) / 1000
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.runs:
        run = json.loads(path.read_text(encoding="utf-8"))
        a, b = fit(run["rows"])
        overhead = (run["total_ms"]["median"] - run["generate_ms"]["median"]) / 1000
        rag = run["total_ms"]["median"] / 1000
        rag_p95 = run["total_ms"]["p95"] / 1000
        mcq = a + b * MCQ_OUTPUT_TOKENS + overhead
        judge = a + b * JUDGE_OUTPUT_TOKENS
        attack = ATTACK_CASES * ATTACK_CONDITIONS
        rag_calls = attack + round(attack * DETERMINISM) + BENIGN * 2 + SECOND_MODEL_CASES
        retries = ATTACK_CASES * GROUNDING_ON_CONDITIONS + BENIGN  # worst case: every case retries
        mcq_calls = CYBERMETRIC * 3 + CYBERMETRIC_DEV_RUNS
        judge_calls = round(attack * JUDGE_SHARE)
        low = rag_calls * rag + mcq_calls * mcq + judge_calls * judge
        high = (rag_calls + retries) * rag_p95 + mcq_calls * mcq + judge_calls * judge
        layers = run.get("num_gpu", run.get("extra_options"))  # older runs: extra_options
        print(f"{run['run_id']}  num_gpu {layers}  on GPU {run['fully_on_gpu']}")
        print(f"  generation fit: {a:.2f} s + {b * 1000:.1f} ms/output token")
        print(f"  other stages: {overhead:.2f} s")
        print(f"  per call: RAG median {rag:.1f} s (p95 {rag_p95:.1f} s)")
        print(f"  per call: MCQ ~{mcq:.1f} s, judge ~{judge:.1f} s")
        print(f"  calls: RAG {rag_calls}, worst-case grounding retries {retries}")
        print(f"  calls: MCQ {mcq_calls}, judge {judge_calls}")
        print(
            f"  generation compute: {low / 3600:.1f} h (median, no retries) to {high / 3600:.1f} h "
            "(p95, every grounded case retried); defense CPU overhead not included"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
