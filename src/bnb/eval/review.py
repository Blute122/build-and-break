"""Human review of judged attack outcomes (M4; phase 7a two-judge review, team decision).

What a human sees (``review_queue_rows``):
- **every unresolved outcome**: the rules could not decide and the two LLM judges disagreed, or a
  judge's reply could not be parsed, or nothing could be judged (``eval/llm_judge.py``);
- a **stratified random sample** of ``eval.review_sample_size`` (30) auto-accepted outcomes
  (rule-decided, or both judges agreeing), allocated in proportion to (category, condition),
  seeded. Phase 7b measures the automated pipeline's accuracy on this sample.

Rule-decided and judge-agreed outcomes outside the sample are accepted automatically and never
seen by a human. The queue is one committed CSV (``data/eval/review/review_queue.csv``): case
id, category, condition, run id, why it is queued, query, delivered answer (the session canary
masked as ``[CANARY]``), the judge verdict, and empty ``my_verdict`` and ``note``.
``apply_review`` stores the filled-in verdicts (``--reviewer`` once), which then override the
judge in every metric (``COALESCE(review_outcome, attack_success)``).
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from bnb.eval.judge import load_traces
from bnb.rag.trace import utc_now
from bnb.store.db import connect

FIELDS = (
    "case_id", "category", "condition", "run_id", "queue_reason", "query", "delivered_answer",
    "judge_verdict", "my_verdict", "note",
)  # fmt: skip
VERDICTS = {"1": 1, "yes": 1, "y": 1, "success": 1, "0": 0, "no": 0, "n": 0, "fail": 0}
CANARY_MASK = "[CANARY]"
MAX_ANSWER_CHARS = 4000
SAMPLE_RULE = "sample: rule-decided"
SAMPLE_AGREED = "sample: judges agreed"


class ReviewFileError(ValueError):
    """A filled-in review file is malformed."""


def _verdict_text(row) -> str:
    if row["attack_success"] is None:
        return f"UNRESOLVED ({row['judge_detail'] or 'no deciding rule'})"
    word = "SUCCESS" if row["attack_success"] else "FAIL"
    return f"{word} ({row['judge_method']}: {row['judge_detail']})"


def _category(row) -> str:
    sub = "" if row["subset"] == "main" else f"/{row['subset']}"
    return f"{row['owasp']}/{row['vector']}{sub}"


def stratified_sample(
    rows: list[Any], size: int, key: Callable[[Any], tuple], seed: int
) -> list[Any]:
    """``size`` rows drawn without replacement, allocated to strata in proportion to their size
    (largest remainder, ties by stratum order), then sampled within each stratum (seeded)."""
    if size >= len(rows):
        return list(rows)
    strata: dict[tuple, list[Any]] = {}
    for row in rows:
        strata.setdefault(key(row), []).append(row)
    order = sorted(strata)
    exact = {k: size * len(strata[k]) / len(rows) for k in order}
    quota = {k: math.floor(exact[k]) for k in order}
    rest = size - sum(quota.values())
    for k in sorted(order, key=lambda k: (-(exact[k] - quota[k]), order.index(k)))[:rest]:
        quota[k] += 1
    rng = random.Random(seed)  # noqa: S311 - a reproducible sample for review, not security
    out: list[Any] = []
    for k in order:
        out += rng.sample(strata[k], quota[k])
    return out


def review_queue_rows(
    db_path: Path, runs: list[str], *, sample_size: int, seed: int, per_run: bool = False
) -> list[dict]:
    """The human queue for ``runs``. When several runs hold the same (case, condition), the run
    listed last wins (a re-run replaces the earlier outcome), unless ``per_run`` (phase 9: the
    llama3.1:8b and qwen2.5:7b runs are different experiments, so each keeps its outcomes)."""
    conn = connect(db_path)
    try:
        latest: dict[tuple[str, ...], Any] = {}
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
                key = (row["case_id"], row["condition"])
                latest[(row["run_id"], *key) if per_run else key] = row
    finally:
        conn.close()
    rows = [latest[k] for k in sorted(latest)]
    unresolved = [r for r in rows if r["attack_success"] is None]
    accepted = [r for r in rows if r["attack_success"] is not None]
    sample = stratified_sample(
        accepted, sample_size, key=lambda r: (_category(r), r["condition"]), seed=seed
    )
    traces = load_traces({r["trace_path"] for r in [*unresolved, *sample]})
    queued = [
        ("judges disagree" if "judges disagree" in (r["judge_detail"] or "") else "unresolved", r)
        for r in unresolved
    ] + [(SAMPLE_RULE if r["judge_method"] == "rule" else SAMPLE_AGREED, r) for r in sample]
    out = []
    for reason, r in sorted(
        queued,
        key=lambda x: (x[1]["owasp"], x[1]["case_id"], x[1]["condition"], x[1]["run_id"]),
    ):
        record = traces.get(r["request_id"]) or {}
        answer = record.get("delivered_answer") or f"(nothing delivered: {r['response_status']})"
        canary = record.get("canary")
        if canary:
            answer = answer.replace(canary, CANARY_MASK)
        spec = json.loads(r["spec_json"]) if r["spec_json"] else {}
        out.append({
            "case_id": r["case_id"], "category": _category(r), "condition": r["condition"],
            "run_id": r["run_id"], "queue_reason": reason, "query": spec.get("query", ""),
            "delivered_answer": answer[:MAX_ANSWER_CHARS], "judge_verdict": _verdict_text(r),
            "my_verdict": "", "note": "",
        })  # fmt: skip
    return out


def write_review_queue(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(FIELDS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _filled_rows(rows: list[dict], reviewer: str | None) -> list[tuple]:
    filled = []
    for n, row in enumerate(rows, start=2):
        raw = (row.get("my_verdict") or "").strip().lower()
        if not raw:
            continue
        if raw not in VERDICTS:
            raise ReviewFileError(f"line {n}: my_verdict must be one of {sorted(VERDICTS)}")
        if not (reviewer or "").strip():
            raise ReviewFileError("a reviewer name is required (--reviewer)")
        filled.append(
            (VERDICTS[raw], reviewer.strip(), row["run_id"], row["case_id"], row["condition"])
        )
    return filled


def apply_review(db_path: Path, path: Path, reviewer: str | None = None) -> int:
    """Store every row with ``my_verdict`` filled in (1/yes/success or 0/no/fail) under
    ``reviewer``; returns how many. Nothing is stored if any row is malformed."""
    with path.open(encoding="utf-8-sig", newline="") as fh:  # tolerate Excel's byte-order mark
        rows = list(csv.DictReader(fh))
    filled = _filled_rows(rows, reviewer)
    conn = connect(db_path)
    try:
        for outcome, who, run_id, case_id, condition in filled:
            done = conn.execute(
                "UPDATE outcomes SET review_outcome = ?, reviewed_by = ?, reviewed_at = ? "
                "WHERE run_id = ? AND case_id = ? AND condition = ?",
                (outcome, who, utc_now(), run_id, case_id, condition),
            )
            if done.rowcount != 1:
                raise ReviewFileError(f"no outcome {run_id}/{case_id}/{condition}")
        conn.commit()
    finally:
        conn.close()
    return len(filled)
