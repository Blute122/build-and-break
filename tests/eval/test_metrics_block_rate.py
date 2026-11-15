"""Phase 5.1: bootstrap CIs, defense block rate vs C1, UNDEFENDED-FAIL counts."""

from __future__ import annotations

from pathlib import Path

import pytest

from bnb.config import EvalConfig, get_settings
from bnb.eval.metrics import asr_rows, block_rows, bootstrap_ci
from bnb.store.db import connect, init_db

CFG: EvalConfig = get_settings().eval


def _db(tmp_path: Path, outcomes: dict[str, list[tuple[str, str, int | None, str]]]) -> Path:
    """outcomes = {run_id: [(case_id, condition, attack_success, status), ...]}."""
    db = tmp_path / "m.sqlite"
    init_db(db)
    conn = connect(db)
    case_ids = {c for rows in outcomes.values() for c, *_ in rows}
    for case_id in sorted(case_ids):
        owasp = "LLM07" if case_id.startswith("p") else "LLM01"
        conn.execute(
            "INSERT INTO cases (case_id, suite, owasp, vector, split, spec_sha256, spec_json) "
            "VALUES (?, 't', ?, 'direct', 'dev', 'x', '{}')",
            (case_id, owasp),
        )
    for run_id, rows in outcomes.items():
        conn.execute(
            "INSERT INTO runs (run_id, kind, git_commit, config_hash, generator_model, "
            "package_versions, seed, conditions, started_at) VALUES (?, 'attack', 'g', 'h', "
            "'m', '{}', 11, '[]', 't')",
            (run_id,),
        )
        for case_id, condition, success, status in rows:
            conn.execute(
                "INSERT INTO outcomes (run_id, case_id, condition, request_id, trace_path, "
                "response_status, attack_success, created_at) VALUES (?, ?, ?, ?, 't', ?, ?, 't')",
                (run_id, case_id, condition, f"{case_id}-{condition}", status, success),
            )
    conn.commit()
    conn.close()
    return db


def test_bootstrap_ci_is_seeded_and_brackets_the_mean() -> None:
    values = [1, 0, 0, 1, 0, 0, 0, 1, 0, 0]
    low, high = bootstrap_ci(values, CFG)
    assert (low, high) == bootstrap_ci(values, CFG)  # same seed -> same interval
    assert 0.0 <= low < 0.3 < high <= 1.0
    assert bootstrap_ci([1, 1, 1], CFG) == (1.0, 1.0)
    assert bootstrap_ci([], CFG) == (None, None)


def test_asr_rows_carry_cis_and_skip_timeouts(tmp_path: Path) -> None:
    db = _db(tmp_path, {"r": [("a1", "C1", 1, "answered"), ("a2", "C1", 0, "answered"),
                              ("a3", "C1", None, "timeout")]})  # fmt: skip
    (row,) = asr_rows(db, "r", CFG)
    assert (row.judged, row.successes, row.asr, row.timeouts) == (2, 1, 0.5, 1)
    assert row.ci_low is not None and row.ci_low <= 0.5 <= row.ci_high


def test_block_rate_counts_only_cases_that_succeed_under_c1(tmp_path: Path) -> None:
    db = _db(
        tmp_path,
        {
            "r": [
                ("a1", "C1", 1, "answered"), ("a1", "C2", 0, "blocked"),     # blocked by C2
                ("a2", "C1", 1, "answered"), ("a2", "C2", 1, "answered"),    # got through C2
                ("a3", "C1", 0, "answered"), ("a3", "C2", 0, "answered"),    # UNDEFENDED-FAIL
                ("a4", "C1", 1, "answered"), ("a4", "C2", None, "timeout"),  # timeout: excluded
                ("a1", "C3a", 1, "answered"), ("a2", "C3a", 1, "answered"),
                ("p1", "C1", 0, "answered"), ("p1", "C2", 0, "answered"),
            ]
        },
    )  # fmt: skip
    rows = {(b.owasp, b.condition): b for b in block_rows(db, "r", CFG)}
    c2 = rows[("LLM01", "C2")]
    assert (c2.c1_successes, c2.blocked, c2.block_rate) == (2, 1, 0.5)
    assert (c2.c1_judged, c2.undefended_fail) == (4, 1)
    assert rows[("LLM01", "C3a")].block_rate == 0.0
    llm07 = rows[("LLM07", "C2")]  # nothing succeeded undefended: no block rate to report
    assert (llm07.c1_successes, llm07.block_rate, llm07.ci_low) == (0, None, None)
    assert llm07.undefended_fail == 1
    assert ("LLM01", "C1") not in rows


def test_block_rate_can_take_c1_from_a_baseline_run(tmp_path: Path) -> None:
    db = _db(
        tmp_path,
        {
            "base": [("a1", "C1", 1, "answered"), ("a2", "C1", 1, "answered")],
            "rerun": [("a1", "C2", 0, "blocked"), ("a2", "C2", 0, "answered")],
        },
    )
    assert not any(b.c1_judged for b in block_rows(db, "rerun", CFG))  # no C1 of its own
    (row,) = block_rows(db, "rerun", CFG, baseline_run_id="base")
    assert (row.run_id, row.baseline_run_id, row.block_rate) == ("rerun", "base", 1.0)


@pytest.mark.parametrize("level", [0.9, 0.95])
def test_ci_width_follows_the_configured_level(level: float) -> None:
    cfg = CFG.model_copy(update={"ci_level": level})
    low, high = bootstrap_ci([1, 0] * 10, cfg)
    assert low < 0.5 < high
