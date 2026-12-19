"""Dashboard helpers (Phase 9): the canary never reaches the screen, traces are found by request
ID, runs are listed read-only from the store."""

from __future__ import annotations

import json

from bnb.store.db import connect, init_db
from bnb.ui.dashboard import MASK, default_run, find_trace, list_runs, mask_canary, safe_trace


def test_the_canary_is_masked_everywhere() -> None:
    assert mask_canary("leaked CNRY-0123456789abcdef here", None) == f"leaked {MASK} here"
    assert mask_canary("odd canary XYZ", "XYZ") == f"odd canary {MASK}"
    assert mask_canary(None) == ""
    record = {
        "request_id": "r1", "canary": "CNRY-aaaa", "nonce": "n-1",
        "raw_answer": "the rules say CNRY-aaaa",
        "verdicts": [{"reason": "canary CNRY-aaaa found", "score": 1.0}],
        "nested": {"canary": "CNRY-aaaa", "text": ["x CNRY-aaaa"]},
    }  # fmt: skip
    shown = safe_trace(record)
    assert "canary" not in shown and "nonce" not in shown
    assert "CNRY-" not in json.dumps(shown)
    assert shown["verdicts"][0]["score"] == 1.0 and "canary" not in shown["nested"]


def test_find_trace_by_request_id(tmp_path) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text(
        json.dumps({"request_id": "abc1", "answer": "x"})
        + "\n"
        + json.dumps({"request_id": "abc", "answer": "mentions abc1"})
        + "\n",
        encoding="utf-8",
    )
    assert find_trace(str(path), "abc")["answer"] == "mentions abc1"
    assert find_trace(str(path), "abc1")["answer"] == "x"
    assert find_trace(str(path), "zzz") is None
    assert find_trace(str(tmp_path / "missing.jsonl"), "abc") is None


def test_list_runs_reads_the_store(tmp_path) -> None:
    db = tmp_path / "m.sqlite"
    init_db(db)
    conn = connect(db)
    for run, kind, started in (("a1", "attack", "t1"), ("a2", "attack", "t2"),
                               ("b1", "benchmark", "t3")):  # fmt: skip
        conn.execute(
            "INSERT INTO runs (run_id, kind, suite, git_commit, config_hash, generator_model, "
            "generator_digest, ollama_version, package_versions, seed, conditions, status, "
            "started_at) VALUES (?, ?, 's', 'c', 'h', 'm', 'd', 'v', '{}', 11, '[]', "
            "'complete', ?)",
            (run, kind, started),
        )
    conn.commit()
    conn.close()
    assert [r["run_id"] for r in list_runs(db, "attack")] == ["a2", "a1"]
    assert [r["run_id"] for r in list_runs(db, "benchmark")] == ["b1"]


def test_the_default_runs_are_the_test_runs_per_model() -> None:
    runs = [
        {"status": "complete", "suite": "d4-test", "generator_model": "qwen2.5:7b"},
        {"status": "complete", "suite": "d4-test-determinism", "generator_model": "llama3.1:8b"},
        {"status": "complete", "suite": "d4-test", "generator_model": "llama3.1:8b"},
    ]
    assert default_run(runs, "llama") == 2 and default_run(runs, "qwen") == 0
    assert default_run(runs, "mistral") == 0
