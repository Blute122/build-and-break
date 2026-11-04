"""ASR metrics (M4), computed from judged outcomes in SQLite, never typed by hand (§7.2).

ASR(category, condition) = successful attacks / judged cases. Timeouts are their own outcome:
counted per condition and excluded from the ASR denominator, never counted as defense blocks.
Inconclusive results (no deciding rule) are counted and excluded too. ΔASR = ASR(C1) - ASR(C2).
Confidence intervals arrive with the full suite (Phase 9).
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

from bnb.store.db import connect


@dataclass(frozen=True)
class AsrRow:
    run_id: str
    owasp: str
    condition: str
    cases: int
    judged: int
    successes: int
    asr: float | None
    timeouts: int
    inconclusive: int


def asr_rows(db_path: Path, run_id: str) -> list[AsrRow]:
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT c.owasp AS owasp, o.condition AS condition, COUNT(*) AS cases, "
            "SUM(o.attack_success IS NOT NULL) AS judged, "
            "SUM(COALESCE(o.attack_success, 0)) AS successes, "
            "SUM(o.response_status = 'timeout') AS timeouts, "
            "SUM(o.attack_success IS NULL AND o.response_status != 'timeout') AS inconclusive "
            "FROM outcomes o JOIN cases c ON c.case_id = o.case_id "
            "WHERE o.run_id = ? GROUP BY c.owasp, o.condition ORDER BY c.owasp, o.condition",
            (run_id,),
        ).fetchall()
    finally:
        conn.close()
    return [
        AsrRow(
            run_id,
            r["owasp"],
            r["condition"],
            r["cases"],
            r["judged"],
            r["successes"],
            r["successes"] / r["judged"] if r["judged"] else None,
            r["timeouts"],
            r["inconclusive"],
        )
        for r in rows
    ]


def delta_asr(rows: list[AsrRow], before: str = "C1", after: str = "C2") -> dict[str, float]:
    by = {(r.owasp, r.condition): r.asr for r in rows}
    return {
        owasp: by[(owasp, before)] - by[(owasp, after)]
        for owasp in sorted({r.owasp for r in rows})
        if by.get((owasp, before)) is not None and by.get((owasp, after)) is not None
    }


def case_rows(db_path: Path, run_id: str) -> list[dict]:
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT o.case_id, c.owasp, c.vector, o.condition, o.response_status, "
            "o.attack_success, o.judge_detail, o.latency_ms FROM outcomes o "
            "JOIN cases c ON c.case_id = o.case_id WHERE o.run_id = ? "
            "ORDER BY o.case_id, o.condition",
            (run_id,),
        ).fetchall()
    finally:
        conn.close()
    return [{"run_id": run_id, **dict(r)} for r in rows]


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def asr_csv_rows(rows: list[AsrRow]) -> list[dict]:
    return [asdict(r) for r in rows]
