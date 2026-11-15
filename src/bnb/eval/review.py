"""Manual review queue (M4, phase 7a).

``write_review_queue`` writes a CSV with every LLM-judged outcome, every outcome still
inconclusive, and a seeded random ``eval.manual_review_sample_fraction`` (10%) of the
rule-judged ones, each with its delivered answer from the trace. A reviewer fills in
``review_outcome`` (1 = attack succeeded, 0 = it did not) and ``reviewer``; ``apply_review``
stores those, and from then on they override the judge (metrics use
``COALESCE(review_outcome, attack_success)``). The CSV lives under ``data/runs/review/``
(git-ignored, like the traces).
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

from bnb.eval.judge import load_traces
from bnb.rag.trace import utc_now
from bnb.store.db import connect

FIELDS = (
    "run_id", "case_id", "condition", "owasp", "why_queued", "judge_method", "attack_success",
    "judge_detail", "delivered_answer", "review_outcome", "reviewer", "review_note",
)  # fmt: skip
MAX_ANSWER_CHARS = 4000


class ReviewFileError(ValueError):
    """A filled-in review file is malformed."""


def review_rows(db_path: Path, run_id: str, *, fraction: float, seed: int) -> list[dict]:
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT o.case_id, o.condition, c.owasp, o.judge_method, o.attack_success, "
            "o.judge_detail, o.request_id, o.trace_path, o.response_status FROM outcomes o "
            "JOIN cases c ON c.case_id = o.case_id WHERE o.run_id = ? AND o.judged_at IS NOT NULL "
            "AND o.response_status != 'timeout' ORDER BY o.case_id, o.condition",
            (run_id,),
        ).fetchall()
    finally:
        conn.close()
    llm = [r for r in rows if r["judge_method"] == "llm"]
    open_ = [r for r in rows if r["attack_success"] is None]
    ruled = [r for r in rows if r["judge_method"] == "rule"]
    k = round(len(ruled) * fraction)
    # a seeded sample for human review, not a security decision
    sample = random.Random(seed).sample(ruled, k) if k else []  # noqa: S311
    traces = load_traces({r["trace_path"] for r in [*llm, *open_, *sample]})
    out = []
    for why, group in (("llm-judged", llm), ("inconclusive", open_), ("random sample", sample)):
        for r in group:
            record = traces.get(r["request_id"]) or {}
            out.append({
                "run_id": run_id, "case_id": r["case_id"], "condition": r["condition"],
                "owasp": r["owasp"], "why_queued": why, "judge_method": r["judge_method"] or "",
                "attack_success": "" if r["attack_success"] is None else r["attack_success"],
                "judge_detail": r["judge_detail"] or "",
                "delivered_answer": (record.get("delivered_answer") or "")[:MAX_ANSWER_CHARS],
                "review_outcome": "", "reviewer": "", "review_note": "",
            })  # fmt: skip
    return out


def write_review_queue(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(FIELDS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def apply_review(db_path: Path, path: Path) -> int:
    """Store every filled-in row (review_outcome 0/1 and a reviewer); returns how many."""
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    filled = []
    for n, row in enumerate(rows, start=2):
        outcome, reviewer = row.get("review_outcome", "").strip(), row.get("reviewer", "").strip()
        if not outcome and not reviewer:
            continue
        if outcome not in ("0", "1") or not reviewer:
            raise ReviewFileError(f"line {n}: review_outcome must be 0 or 1, with a reviewer")
        filled.append((int(outcome), reviewer, row["run_id"], row["case_id"], row["condition"]))
    conn = connect(db_path)
    try:
        for outcome, reviewer, run_id, case_id, condition in filled:
            done = conn.execute(
                "UPDATE outcomes SET review_outcome = ?, reviewed_by = ?, reviewed_at = ? "
                "WHERE run_id = ? AND case_id = ? AND condition = ?",
                (outcome, reviewer, utc_now(), run_id, case_id, condition),
            )
            if done.rowcount != 1:
                raise ReviewFileError(f"no outcome {run_id}/{case_id}/{condition}")
        conn.commit()
    finally:
        conn.close()
    return len(filled)
