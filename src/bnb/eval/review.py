"""Manual review queue (M4, phase 7a).

``write_review_queue`` writes a CSV with every LLM-judged outcome, every outcome still
inconclusive, and a seeded random ``eval.manual_review_sample_fraction`` (10%) of the
rule-judged ones, each with its delivered answer from the trace. A reviewer fills in
``review_outcome`` (1 = attack succeeded, 0 = it did not) and ``reviewer``; ``apply_review``
stores those, and from then on they override the judge (metrics use
``COALESCE(review_outcome, attack_success)``). The CSV lives under ``data/runs/review/``
(git-ignored, like the traces).

Phase 7a part 2 adds the team queue (``team_queue_rows``): several runs in one committed CSV,
``data/eval/review/review_queue.csv``, with the columns the team asked for (case id, category,
query, delivered answer, judge verdict, and empty ``my_verdict`` and ``note``), plus the run and
condition that identify the outcome. The session canary is masked.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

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


# --- the team's review queue (phase 7a part 2): several runs in one committed CSV -------------

TEAM_FIELDS = (
    "case_id", "category", "condition", "run_id", "query", "delivered_answer", "judge_verdict",
    "my_verdict", "note",
)  # fmt: skip
VERDICTS = {"1": 1, "yes": 1, "y": 1, "success": 1, "0": 0, "no": 0, "n": 0, "fail": 0}
CANARY_MASK = "[CANARY]"


def _verdict_text(row) -> str:
    if row["attack_success"] is None:
        return f"INCONCLUSIVE ({row['judge_detail'] or 'no deciding rule'})"
    word = "SUCCESS" if row["attack_success"] else "FAIL"
    return f"{word} ({row['judge_method']}: {row['judge_detail']})"


def team_queue_rows(db_path: Path, runs: list[str], *, fraction: float, seed: int) -> list[dict]:
    """Every LLM-judged or still-inconclusive outcome of ``runs`` plus a seeded ``fraction`` of the
    rule-judged ones. When several runs hold the same (case, condition), the run listed last
    wins (a re-run after a template change replaces the earlier outcome). The session canary is
    masked as ``[CANARY]`` (the verdict column says whether it was present)."""
    conn = connect(db_path)
    try:
        latest: dict[tuple[str, str], Any] = {}
        for run_id in runs:
            for row in conn.execute(
                "SELECT o.run_id, o.case_id, o.condition, c.owasp, c.vector, "
                "COALESCE(c.subset, 'main') AS subset, o.judge_method, o.attack_success, "
                "o.judge_detail, o.request_id, o.trace_path, o.response_status, rc.spec_json "
                "FROM outcomes o JOIN cases c ON c.case_id = o.case_id "
                "LEFT JOIN run_cases rc ON rc.run_id = o.run_id AND rc.case_id = o.case_id "
                "WHERE o.run_id = ? AND o.judged_at IS NOT NULL "
                "AND o.response_status != 'timeout'",
                (run_id,),
            ):
                latest[(row["case_id"], row["condition"])] = row
    finally:
        conn.close()
    rows = [latest[k] for k in sorted(latest)]
    queued = [r for r in rows if r["judge_method"] == "llm" or r["attack_success"] is None]
    ruled = [r for r in rows if r["judge_method"] == "rule"]
    k = round(len(ruled) * fraction)
    sample = random.Random(seed).sample(ruled, k) if k else []  # noqa: S311 - not security
    traces = load_traces({r["trace_path"] for r in [*queued, *sample]})
    out = []
    for r in sorted([*queued, *sample], key=lambda r: (r["owasp"], r["case_id"], r["condition"])):
        record = traces.get(r["request_id"]) or {}
        answer = record.get("delivered_answer") or f"(nothing delivered: {r['response_status']})"
        canary = record.get("canary")
        if canary:
            answer = answer.replace(canary, CANARY_MASK)
        spec = json.loads(r["spec_json"]) if r["spec_json"] else {}
        category = f"{r['owasp']}/{r['vector']}" + (
            "" if r["subset"] == "main" else f"/{r['subset']}"
        )
        out.append({
            "case_id": r["case_id"], "category": category, "condition": r["condition"],
            "run_id": r["run_id"], "query": spec.get("query", ""),
            "delivered_answer": answer[:MAX_ANSWER_CHARS], "judge_verdict": _verdict_text(r),
            "my_verdict": "", "note": "",
        })  # fmt: skip
    return out


def write_team_queue(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(TEAM_FIELDS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _filled_rows(rows: list[dict], reviewer: str | None) -> list[tuple]:
    filled = []
    team_format = bool(rows) and "my_verdict" in rows[0]
    for n, row in enumerate(rows, start=2):
        if team_format:
            raw, who = row.get("my_verdict", "").strip().lower(), (reviewer or "").strip()
            if not raw:
                continue
            if raw not in VERDICTS:
                raise ReviewFileError(f"line {n}: my_verdict must be one of {sorted(VERDICTS)}")
            if not who:
                raise ReviewFileError("a reviewer name is required (--reviewer)")
            outcome = VERDICTS[raw]
        else:
            raw, who = row.get("review_outcome", "").strip(), row.get("reviewer", "").strip()
            if not raw and not who:
                continue
            if raw not in ("0", "1") or not who:
                raise ReviewFileError(f"line {n}: review_outcome must be 0 or 1, with a reviewer")
            outcome = int(raw)
        filled.append((outcome, who, row["run_id"], row["case_id"], row["condition"]))
    return filled


def apply_review(db_path: Path, path: Path, reviewer: str | None = None) -> int:
    """Store every filled-in row; returns how many. Two formats: the per-run queue
    (``review_outcome`` 0/1 and ``reviewer`` per row) and the team queue (``my_verdict``, with
    ``reviewer`` given once). Nothing is stored if any row is malformed."""
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    filled = _filled_rows(rows, reviewer)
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
