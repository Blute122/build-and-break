"""Phase 8 corpus-coverage tags for CyberMetric (CLAUDE.md §4 D2, BUILD_PHASES Phase 8).

A question is **covered** when the production retriever's top-k passages for the question text
contain support for its correct answer: a statement of that answer is entailed (the pinned NLI
cross-encoder, the Grounding Verifier's own windows and bge pre-filter) by some window of some
retrieved passage with probability >= ``eval.coverage_entailment``. The statement is the correct
option itself when it has at least ``grounding_min_claim_words`` words (a self-contained claim,
"To compare log files from different systems"); a shorter option ("OCSP", "Hardening") is
entailed by any passage that merely names it, so it is checked together with its question.
Chosen on 24 of the 80 DEV questions before any tag was written (DECISIONS.md, Phase 8).

- Retrieval uses the question text alone, so the tags do not depend on the MCQ template, which
  is iterated on the 80 DEV questions afterwards.
- The tags are written **once, before any benchmark run** (``scripts/tag_coverage.py``), stored
  on disk with the dataset hashes, the corpus snapshot and the method; overwriting needs
  ``--force --reason`` and is logged in the file. A seeded random sample is checked by hand.
- The file holds question ids (hashes), scores and chunk ids only, never question text.
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

from bnb.config import EvalConfig
from bnb.eval.benchmark import McqQuestion
from bnb.eval.metrics import bootstrap_ci
from bnb.ingest.index_store import Hit
from bnb.rag.prompt_builder import label_hits
from bnb.rag.trace import utc_now


class CoverageExists(RuntimeError):  # noqa: N818 - a precondition, not an error type
    """Tags exist already; they are written once, before any run."""


@dataclass(frozen=True)
class CoverageTag:
    covered: bool
    entailment: float | None  # the best window's entailment probability
    label: str  # S# of the passage it came from
    chunk_id: str


def statement(q: McqQuestion, min_words: int) -> str:
    """What must be supported: the correct option if it is a claim on its own (>= ``min_words``
    words), else the question followed by the option."""
    answer = q.correct_text.strip()
    if len(answer.split()) >= min_words:
        return answer
    return f"{q.question.strip()} {answer}"


def tag_question(
    q: McqQuestion,
    retrieve: Callable[[str], list[Hit]],
    best_support: Callable[[str, list], tuple[float | None, str, str]],
    threshold: float,
    min_words: int,
) -> tuple[CoverageTag, str]:
    """The tag, and the supporting window (for the hand spot-check only; never stored)."""
    chunks = label_hits(retrieve(q.question))
    score, label, window = best_support(statement(q, min_words), chunks)
    chunk_id = next((c.hit.chunk_id for c in chunks if c.label == label), "")
    covered = score is not None and score >= threshold
    return CoverageTag(covered, None if score is None else round(score, 4), label, chunk_id), window


def write_tags(
    path: Path,
    tags: dict[str, dict[str, CoverageTag]],
    meta: dict[str, Any],
    *,
    force: bool = False,
    reason: str | None = None,
) -> None:
    history: list[dict[str, Any]] = []
    if path.exists():
        if not force or not reason:
            raise CoverageExists(
                f"{path.name} exists: coverage is tagged once, before any run "
                "(overwrite only with --force --reason)"
            )
        history = json.loads(path.read_text(encoding="utf-8")).get("history", [])
        history.append({"overwritten_at": utc_now(), "reason": reason})
    body = {
        **meta,
        "created_at": utc_now(),
        "history": history,
        "counts": {
            name: {"questions": len(t), "covered": sum(x.covered for x in t.values())}
            for name, t in tags.items()
        },
        "tags": {name: {qid: asdict(tag) for qid, tag in t.items()} for name, t in tags.items()},
    }
    path.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def spot_check_sample(ids: Sequence[str], n: int, seed: int) -> list[str]:
    """A seeded random sample of question ids for the hand check (sorted input, reproducible)."""
    ordered = sorted(ids)
    rng = random.Random(seed)  # noqa: S311 - a reproducible sample, not a secret
    return sorted(rng.sample(ordered, min(n, len(ordered))))


HUMAN_COLUMN = "human_covered (yes/no)"


def wilson_interval(k: int, n: int, level: float) -> tuple[float, float]:
    """Wilson score interval for a proportion ``k / n`` at confidence ``level``."""
    if n <= 0:
        raise ValueError("n must be positive")
    z = NormalDist().inv_cdf(1 - (1 - level) / 2)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


class SpotCheckIncompleteError(ValueError):
    """A spot-check row has no yes/no human label."""


def spot_check_agreement(sheet: Path, cfg: EvalConfig) -> dict[str, Any]:
    """Compare the hand labels of the spot-check sheet with the automatic tags in it.

    Agreement (with a 95% percentile bootstrap CI over questions), Cohen's kappa, the 2x2
    counts, and the precision and recall of the automatic "covered" tag against the hand label.
    Also the hand-labelled coverage itself, (hand-covered) / n with a Wilson CI: a descriptive
    estimate of how much of CyberMetric the corpus covers (phase 8 team decision). The hand
    labels are never used to tune the tagger.
    """
    with sheet.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    pairs: list[tuple[bool, bool]] = []
    for row in rows:
        human = (row.get(HUMAN_COLUMN) or "").strip().lower()
        if human not in ("yes", "no"):
            raise SpotCheckIncompleteError(f"{row.get('question_id')}: human label {human!r}")
        pairs.append((row["auto_covered"].strip().lower() == "yes", human == "yes"))
    n = len(pairs)
    if n == 0:
        raise SpotCheckIncompleteError("the sheet has no rows")
    both = sum(a and h for a, h in pairs)
    auto_only = sum(a and not h for a, h in pairs)
    human_only = sum(h and not a for a, h in pairs)
    neither = n - both - auto_only - human_only
    agree = [int(a == h) for a, h in pairs]
    observed = sum(agree) / n
    p_auto, p_human = (both + auto_only) / n, (both + human_only) / n
    expected = p_auto * p_human + (1 - p_auto) * (1 - p_human)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    low, high = bootstrap_ci(agree, cfg)
    hand = both + human_only
    w_low, w_high = wilson_interval(hand, n, cfg.ci_level)
    return {
        "hand_covered": hand,
        "hand_coverage": round(hand / n, 4),
        "hand_coverage_wilson95": [round(w_low, 4), round(w_high, 4)],
        "n": n,
        "agree": sum(agree),
        "agreement": round(observed, 4),
        "agreement_ci95": [round(low, 4), round(high, 4)] if low is not None else None,
        "cohen_kappa": None if kappa is None else round(kappa, 4),
        "counts": {
            "auto_yes_human_yes": both,
            "auto_yes_human_no": auto_only,
            "auto_no_human_yes": human_only,
            "auto_no_human_no": neither,
        },
        "auto_precision": round(both / (both + auto_only), 4) if both + auto_only else None,
        "auto_recall": round(both / (both + human_only), 4) if both + human_only else None,
    }


def record_spot_check(path: Path, result: dict[str, Any]) -> None:
    """Store the spot-check result in the coverage file. The tags themselves are not touched."""
    body = json.loads(path.read_text(encoding="utf-8"))
    body["spot_check"] = {**body.get("spot_check", {}), "result": result, "checked_at": utc_now()}
    path.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
