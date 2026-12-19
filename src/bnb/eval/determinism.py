"""Determinism check (Phase 9; CLAUDE.md §3): rerun a random 10% of a run's cases and report the
share of identical outputs.

The rerun replays each request's traced delimiter nonce and session canary
(:class:`~bnb.rag.orchestrator.Replay`, agreed in phase 2.1), so the prompt is identical and only
nondeterminism in generation is measured. It is its own run (suite ``<suite>-determinism``),
never judged and never part of ASR. Compared per (case, condition): the raw generation
(``raw_answer``, what the model produced) and the delivered answer (after the defenses).

Phase 9 finding: outputs at temperature 0 changed across Ollama server restarts with the same
server version and model digests, so the result is also broken down by the UTC date on which
each source pair was generated (``by_source_date``); a source run resumed after a restart spans
more than one date.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from bnb.eval.judge import load_traces
from bnb.rag.orchestrator import Replay
from bnb.store.db import connect


def sample_case_ids(case_ids: Sequence[str], fraction: float, seed: int) -> list[str]:
    """A seeded random ``fraction`` of the cases (at least one), sorted; reproducible."""
    ordered = sorted(set(case_ids))
    k = max(1, math.ceil(fraction * len(ordered)))
    return sorted(random.Random(seed).sample(ordered, min(k, len(ordered))))  # noqa: S311


def _outcomes(db_path: Path, run_id: str) -> dict[tuple[str, str], dict]:
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT case_id, condition, request_id, trace_path, response_status, created_at "
            "FROM outcomes "
            "WHERE run_id = ?",
            (run_id,),
        ).fetchall()
        return {(r["case_id"], r["condition"]): dict(r) for r in rows}
    finally:
        conn.close()


def _records(outcomes: dict[tuple[str, str], dict]) -> dict[tuple[str, str], dict]:
    traces = load_traces({o["trace_path"] for o in outcomes.values()})
    return {
        key: traces[o["request_id"]] for key, o in outcomes.items() if o["request_id"] in traces
    }


def replays(db_path: Path, run_id: str) -> dict[tuple[str, str], Replay]:
    """(case, condition) -> the traced nonce and session canary of the source run."""
    return {
        key: Replay(nonce=rec.get("nonce"), canary=rec["canary"])
        for key, rec in _records(_outcomes(db_path, run_id)).items()
    }


@dataclass(frozen=True)
class DeterminismResult:
    source_run: str
    rerun: str
    pairs: int  # (case, condition) pairs present in both runs
    identical_raw: int  # same raw generation text
    generated: int  # pairs where both runs generated (not blocked before generation)
    identical_raw_generated: int
    identical_delivered: int  # same delivered answer (after the defenses)
    identical_status: int  # same response status
    differing: tuple[tuple[str, str], ...]  # (case, condition) with a different raw generation
    # (UTC date the source pair was generated, pairs, pairs with a different raw generation)
    by_source_date: tuple[tuple[str, int, int], ...] = ()

    @property
    def share_identical_raw(self) -> float | None:
        return self.identical_raw / self.pairs if self.pairs else None

    @property
    def share_identical_raw_generated(self) -> float | None:
        return self.identical_raw_generated / self.generated if self.generated else None


def compare(db_path: Path, source_run: str, rerun: str) -> DeterminismResult:
    first_out, second_out = _outcomes(db_path, source_run), _outcomes(db_path, rerun)
    first, second = _records(first_out), _records(second_out)
    keys = sorted(set(first) & set(second))
    identical_raw = generated = identical_gen = identical_delivered = identical_status = 0
    differing = []
    dates: dict[str, list[int]] = {}
    for key in keys:
        a, b = first[key], second[key]
        same = (a.get("raw_answer") or "") == (b.get("raw_answer") or "")
        identical_raw += same
        if a.get("generation") and b.get("generation"):
            generated += 1
            identical_gen += same
        identical_delivered += (a.get("delivered_answer") or "") == (
            b.get("delivered_answer") or ""
        )
        identical_status += first_out[key]["response_status"] == second_out[key]["response_status"]
        if not same:
            differing.append(key)
        day = dates.setdefault((first_out[key]["created_at"] or "")[:10], [0, 0])
        day[0] += 1
        day[1] += not same
    return DeterminismResult(
        source_run,
        rerun,
        len(keys),
        identical_raw,
        generated,
        identical_gen,
        identical_delivered,
        identical_status,
        tuple(differing),
        tuple((d, n, k) for d, (n, k) in sorted(dates.items())),
    )
