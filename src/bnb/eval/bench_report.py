"""Benchmark metrics of one stored run (M5), shared by ``scripts/run_benchmark.py``,
``scripts/export_report.py`` and the dashboard. Computed from stored rows only.

- CyberMetric: the reported set is the 500 minus the 80 DEV questions; the full 500 is also
  given, flagged. Accuracy counts insufficient-evidence answers as wrong.
- Benign set: Recall@5, groundedness, false-block rate (all and about attacks), latency.
- Corpus coverage: the hand-labelled 50-question sample only, with a Wilson CI (Phase 8: the
  automatic tags are not used in any metric).
"""

from __future__ import annotations

import json

from bnb.config import get_settings
from bnb.eval.benchmark import (
    COVERAGE_FILE,
    Metric,
    benign_metrics,
    load_cybermetric,
    mcq_metrics,
    stored_rows,
)
from bnb.eval.benign import load_benign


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
