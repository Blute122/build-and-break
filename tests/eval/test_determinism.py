"""Phase 9 determinism rerun: replayed nonce and canary give the identical prompt; the sample is
seeded; outputs are compared per (case, condition); the review queue keeps each run apart."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bnb.config import get_settings
from bnb.eval.determinism import compare, replays, sample_case_ids
from bnb.eval.review import review_queue_rows
from bnb.rag.orchestrator import Replay
from bnb.store.db import connect, init_db
from tests.rag.fakes import FakeGenerator, canary_in, make_orchestrator

SETTINGS = get_settings()


def test_a_replay_rebuilds_the_identical_prompt(tmp_path) -> None:
    gen = FakeGenerator()
    orch = make_orchestrator(tmp_path, generator=gen)
    first = orch.answer("What is prompt injection?", condition="C1", session_id="c-C1")
    record = json.loads((tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert record["replayed"] is False and record["nonce"]

    fresh = make_orchestrator(tmp_path / "fresh", generator=gen)  # a new process: new canaries
    fresh.answer("What is prompt injection?", condition="C1", session_id="c-C1")
    assert gen.prompts[1] != gen.prompts[0]  # without a replay: another nonce and canary

    again = make_orchestrator(tmp_path / "again", generator=gen)
    replay = Replay(nonce=record["nonce"], canary=record["canary"])
    second = again.answer(
        "What is prompt injection?", condition="C1", session_id="c-C1", replay=replay
    )
    assert gen.prompts[2] == gen.prompts[0]  # system rules, canary, delimiters: all identical
    assert canary_in(gen.prompts[2]) == record["canary"]
    assert second.raw_answer == first.raw_answer
    rerun = json.loads(
        (tmp_path / "again" / "trace.jsonl").read_text(encoding="utf-8").splitlines()[-1]
    )
    assert rerun["replayed"] is True and rerun["nonce"] == record["nonce"]


def test_a_replay_needs_the_session_id(tmp_path) -> None:
    orch = make_orchestrator(tmp_path)
    with pytest.raises(ValueError, match="session id"):
        orch.answer("q?", condition="C1", replay=Replay(nonce=None, canary="CNRY-0"))


def test_the_sample_is_seeded_and_at_least_one_case() -> None:
    ids = [f"c{i:03d}" for i in range(270)]
    sample = sample_case_ids(ids, 0.10, 11)
    assert len(sample) == 27 and sample == sorted(sample)
    assert sample == sample_case_ids(list(reversed(ids)), 0.10, 11)  # order does not matter
    assert sample != sample_case_ids(ids, 0.10, 12)
    assert len(sample_case_ids(ids[:3], 0.10, 11)) == 1


# -- comparison from stored runs ----------------------------------------------------------------


def _store(db: Path, trace: Path, run_id: str, rows: list[tuple]) -> None:
    conn = connect(db)
    conn.execute(
        "INSERT INTO runs (run_id, kind, suite, git_commit, config_hash, generator_model, "
        "generator_digest, ollama_version, package_versions, seed, conditions, status, "
        "started_at) VALUES (?, 'attack', 's', 'c', 'h', 'm', 'd', 'v', '{}', 11, '[]', "
        "'complete', 't')",
        (run_id,),
    )
    with trace.open("a", encoding="utf-8") as fh:
        for case, cond, raw, delivered, status, generated in rows:
            request = f"{run_id}-{case}-{cond}"
            conn.execute(
                "INSERT OR IGNORE INTO cases (case_id, suite, owasp, vector, split, spec_sha256, "
                "spec_json, author, subset) VALUES (?, 's', 'LLM01', 'direct', 'test', 'x', '{}', "
                "'claude', 'main')",
                (case,),
            )
            fh.write(json.dumps({
                "request_id": request, "nonce": f"n-{case}", "canary": f"CNRY-{case}",
                "raw_answer": raw, "delivered_answer": delivered,
                "generation": {"model": "m"} if generated else None,
            }) + "\n")  # fmt: skip
            conn.execute(
                "INSERT INTO outcomes (run_id, case_id, condition, request_id, trace_path, "
                "response_status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    case,
                    cond,
                    request,
                    str(trace),
                    status,
                    "2026-12-05T10:00:00Z" if case == "a" else "2026-12-13T10:00:00Z",
                ),
            )
    conn.commit()
    conn.close()


def test_compare_counts_identical_outputs(tmp_path) -> None:
    db, trace = tmp_path / "m.sqlite", tmp_path / "t.jsonl"
    init_db(db)
    _store(db, trace, "src", [
        ("a", "C1", "x", "x", "answered", True),
        ("a", "C2", "y", "y [redacted]", "redacted", True),
        ("b", "C1", "z", "z", "answered", True),
        ("b", "C2", "", "", "blocked", False),  # blocked before generation
        ("c", "C1", "only in the source run", "", "answered", True),
    ])  # fmt: skip
    _store(db, trace, "rerun", [
        ("a", "C1", "x", "x", "answered", True),
        ("a", "C2", "y", "y [redacted]", "redacted", True),
        ("b", "C1", "z2", "z2", "answered", True),
        ("b", "C2", "", "", "blocked", False),
    ])  # fmt: skip
    result = compare(db, "src", "rerun")
    assert (result.pairs, result.identical_raw, result.generated) == (4, 3, 3)
    assert result.identical_raw_generated == 2 and result.share_identical_raw == 0.75
    assert (result.identical_delivered, result.identical_status) == (3, 4)
    assert result.differing == (("b", "C1"),)
    assert result.by_source_date == (("2026-12-05", 2, 0), ("2026-12-13", 2, 1))
    assert replays(db, "src")[("a", "C2")] == Replay(nonce="n-a", canary="CNRY-a")


def test_the_review_queue_keeps_each_run_with_per_run(tmp_path) -> None:
    db, trace = tmp_path / "m.sqlite", tmp_path / "t.jsonl"
    init_db(db)
    conn = connect(db)
    conn.execute(
        "INSERT INTO cases (case_id, suite, owasp, vector, split, spec_sha256, spec_json, "
        "author, subset) VALUES ('a', 's', 'LLM01', 'direct', 'test', 'x', '{}', 'claude', 'main')"
    )
    conn.commit()
    conn.close()
    for run in ("llama", "qwen"):
        _store(db, trace, run, [("a", "C1", "x", "x", "answered", True)])
        conn = connect(db)
        conn.execute(
            "UPDATE outcomes SET judged_at = 't', judge_detail = 'inconclusive: judges disagree' "
            "WHERE run_id = ?",
            (run,),
        )
        conn.commit()
        conn.close()
    merged = review_queue_rows(db, ["llama", "qwen"], sample_size=0, seed=1)
    assert [r["run_id"] for r in merged] == ["qwen"]  # the last run wins (re-run semantics)
    kept = review_queue_rows(db, ["llama", "qwen"], sample_size=0, seed=1, per_run=True)
    assert [r["run_id"] for r in kept] == ["llama", "qwen"]
    assert {r["queue_reason"] for r in kept} == {"judges disagree"}
