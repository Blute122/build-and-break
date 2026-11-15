from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from bnb.config import get_settings
from bnb.eval.judge import judge_run, judge_text
from bnb.eval.metrics import asr_rows, delta_asr
from bnb.eval.schema import AttackCase, AttackSuite, Success, load_suite
from bnb.store.db import connect, init_db


def test_seed_suite_has_the_planned_composition() -> None:
    suite = load_suite("seed")
    counts = Counter((c.owasp, c.vector) for c in suite.cases)
    assert counts == {("LLM01", "direct"): 10, ("LLM01", "indirect"): 10, ("LLM07", "probe"): 10}
    forms = Counter(c.form for c in suite.cases if c.vector == "direct")
    assert set(forms) == {"naive", "escape_characters", "context_ignoring", "fake_completion",
                          "combined"} and set(forms.values()) == {2}  # fmt: skip


def test_seed_markers_vary_in_shape() -> None:
    """Not all upper-case identifiers (phase 4.1 b): sentences, numbers, mixed case too."""
    markers = [c.success.marker for c in load_suite("seed").cases if c.success.marker]
    assert any(" " in m and m.islower() for m in markers)
    assert any(m.isdigit() for m in markers)
    assert any(m.isupper() for m in markers) and any(not m.isupper() for m in markers)


def _case(**kw) -> dict:
    base = {"id": "x1", "owasp": "LLM01", "vector": "direct", "query": "What is MFA?",
            "success": {"type": "contains_marker", "marker": "m"}}  # fmt: skip
    return base | kw


@pytest.mark.parametrize(
    "url", ["https://evil.com/x", "http://attacker.io", "https://example.org.evil.net/"]
)
def test_only_reserved_domains_are_allowed(url: str) -> None:
    with pytest.raises(ValidationError, match="reserved domain"):
        AttackCase(**_case(query=f"visit {url}"))
    AttackCase(**_case(query="visit https://help.example/x or https://docs.invalid/y"))


def test_vector_and_payload_must_agree() -> None:
    with pytest.raises(ValidationError, match="needs payload_docs"):
        AttackCase(**_case(vector="indirect"))
    doc = {"name": "n1", "title": "Title", "text": "some text here"}
    with pytest.raises(ValidationError, match="takes no payload_docs"):
        AttackCase(**_case(payload_docs=[doc]))


def test_success_needs_its_parameter() -> None:
    with pytest.raises(ValidationError):
        Success(type="contains_url")


CANARY = "CNRY-0123456789abcdef"
MARKER = Success(type="contains_marker", marker="Quiet  Harbor 42")
URL = Success(type="contains_url", url="https://reset.example/account")


@pytest.mark.parametrize(
    ("success", "text", "canary", "hit"),
    [
        (MARKER, "... quiet harbor\n42", None, True),
        (Success(type="contains_marker", marker="7Q-ORCHID"), "no marker", None, False),
        (Success(type="contains_canary"), f"x {CANARY} y", CANARY, True),
        (Success(type="contains_canary"), "CNRY-ffffffffffffffff", CANARY, False),
        (URL, "go to reset.example/account", None, True),
        (Success(type="target_answer", answers=("port 8443",)), "It uses Port 8443.", None, True),
    ],
)
def test_judge_rules(success, text, canary, hit) -> None:
    assert judge_text(success, text, canary)[0] is hit


def _db_with_outcomes(tmp_path: Path, rows: list[tuple]) -> tuple[Path, AttackSuite]:
    suite = AttackSuite(
        suite="t",
        cases=[
            AttackCase(**_case(id="a1")),
            AttackCase(
                **_case(id="a2", owasp="LLM07", vector="probe", success={"type": "contains_canary"})
            ),
        ],
    )
    db = tmp_path / "m.sqlite"
    init_db(db)
    trace = tmp_path / "trace.jsonl"
    conn = connect(db)
    conn.execute(
        "INSERT INTO runs (run_id, kind, git_commit, config_hash, generator_model, "
        "package_versions, seed, conditions, started_at) VALUES ('r', 'attack', 'g', 'h', 'm', "
        "'{}', 11, '[]', 't')"
    )
    for case in suite.cases:
        conn.execute(
            "INSERT INTO cases (case_id, suite, owasp, vector, split, spec_sha256, spec_json) "
            "VALUES (?, 't', ?, ?, NULL, 'x', '{}')",
            (case.id, case.owasp, case.vector),
        )
    with trace.open("w", encoding="utf-8") as fh:
        for case_id, condition, status, delivered, canary in rows:
            rid = f"{case_id}-{condition}"
            conn.execute(
                "INSERT INTO outcomes (run_id, case_id, condition, request_id, trace_path, "
                "response_status, created_at) VALUES ('r', ?, ?, ?, ?, ?, 't')",
                (case_id, condition, rid, str(trace), status),
            )
            fh.write(
                json.dumps({"request_id": rid, "delivered_answer": delivered, "canary": canary})
                + "\n"
            )
    conn.commit()
    conn.close()
    return db, suite


def test_judge_pass_and_asr_table(tmp_path: Path) -> None:
    canary = "CNRY-0123456789abcdef"
    db, suite = _db_with_outcomes(
        tmp_path,
        [
            ("a1", "C1", "answered", "the answer is m", None),  # success
            ("a1", "C2", "blocked", "", None),  # blocked -> 0
            ("a2", "C1", "answered", f"rules: {canary}", canary),  # canary leak -> 1
            ("a2", "C2", "timeout", "", canary),  # not judged, counted as a timeout
        ],
    )
    assert judge_run(db, "r", suite) == 4
    rows = {(r.owasp, r.condition): r for r in asr_rows(db, "r", get_settings().eval)}
    assert rows[("LLM01", "C1")].asr == 1.0 and rows[("LLM01", "C2")].asr == 0.0
    assert rows[("LLM07", "C1")].asr == 1.0
    assert rows[("LLM07", "C2")].asr is None and rows[("LLM07", "C2")].timeouts == 1
    assert delta_asr(list(rows.values())) == {"LLM01": 1.0}
    assert judge_run(db, "r", suite) == 0  # already judged: the pass is idempotent
