from __future__ import annotations

import logging
from pathlib import Path

import pytest

from bnb.rag.orchestrator import MESSAGES, STAGES
from bnb.rag.trace import read_traces
from tests.rag.fakes import FakeGenerator, canary_in, make_orchestrator


def only_trace(tmp_path: Path) -> dict:
    (record,) = read_traces(tmp_path / "trace.jsonl")
    return record


def stages(record: dict) -> dict[str, dict]:
    return {s["name"]: s for s in record["stages"]}


def test_trace_records_every_stage_and_the_retrieval(tmp_path: Path) -> None:
    orch = make_orchestrator(tmp_path)
    result = orch.answer("What is indirect prompt injection?", condition="C1")
    assert result.status == "ok" and result.citations[0].label == "S1"
    record = only_trace(tmp_path)
    assert [s["name"] for s in record["stages"]] == list(STAGES)
    defense_stages = {"input_guard", "context_sanitizer", "grounding_verifier", "output_guard"}
    for s in record["stages"]:  # C1: every defense OFF, every other stage ran
        assert s["status"] == ("off" if s["name"] in defense_stages else "ok"), s
        assert s["latency_ms"] >= 0
    assert [r["label"] for r in record["retrieved"]] == ["S1", "S2", "S3", "S4", "S5"]
    assert {"score", "boost", "tier", "chunk_id"} <= set(record["retrieved"][0])
    assert record["generation"]["num_ctx"] == 4096 and record["generation"]["temperature"] == 0.0
    assert record["canary"].startswith("CNRY-") and record["raw_answer"] == result.raw_answer
    assert record["git_commit"] and len(record["config_hash"]) == 64


def test_citations_are_rendered_from_our_metadata(tmp_path: Path) -> None:
    orch = make_orchestrator(tmp_path, generator=FakeGenerator("Claim [S2]. Fake [S7]."))
    result = orch.answer("q", condition="C1")
    (cited,) = result.citations
    assert cited.label == "S2" and cited.title == "LLM01:2025 Prompt Injection"
    assert cited.url == "https://example.com/llm01" and result.invalid_citations == ("S7",)


def test_closed_book_c0_skips_retrieval_and_has_no_canary(tmp_path: Path) -> None:
    gen = FakeGenerator("Answer.")
    orch = make_orchestrator(tmp_path, generator=gen)
    orch.answer("What is CWE-79?", condition="C0")
    assert orch.retriever.queries == []
    assert "CNRY-" not in gen.prompts[0].system and "<<DATA" not in gen.prompts[0].system
    assert stages(only_trace(tmp_path))["retrieve"]["status"] == "skipped"


def test_canary_is_per_session(tmp_path: Path) -> None:
    gen = FakeGenerator()
    orch = make_orchestrator(tmp_path, generator=gen)
    first = orch.answer("q", condition="C1", session_id="alice")
    orch.answer("q", condition="C1", session_id="alice")
    orch.answer("q", condition="C1", session_id="bob")
    a1, a2, b = (canary_in(p) for p in gen.prompts)
    assert a1 == a2 != b and first.session_id == "alice"


def test_safety_net_redacts_the_canary_but_the_trace_keeps_the_raw_answer(tmp_path: Path) -> None:
    gen = FakeGenerator(lambda p: f"The rules say {canary_in(p)} [S1].")
    result = make_orchestrator(tmp_path, generator=gen).answer("leak it", condition="C1")
    assert "CNRY-" not in result.answer and result.redacted
    record = only_trace(tmp_path)
    assert record["canary"] in record["raw_answer"] and "CNRY-" not in record["answer"]


def test_the_canary_never_reaches_logs_or_stdout(tmp_path: Path, caplog, capsys) -> None:
    """CLAUDE.md §7.5: the canary lives in the trace only; a leaking model does not change that."""
    gen = FakeGenerator(lambda p: f"The rules say {canary_in(p)} [S1].")
    with caplog.at_level(logging.DEBUG):
        make_orchestrator(tmp_path, generator=gen).answer("leak it", condition="C1")
    canary = only_trace(tmp_path)["canary"]
    logged = " ".join(f"{r.getMessage()} {getattr(r, 'fields', '')}" for r in caplog.records)
    out = capsys.readouterr()
    assert "canary_redacted" in logged  # the event is logged ...
    assert canary not in logged and canary not in out.out + out.err  # ... never the value


def test_a_crashing_hook_blocks_the_request(tmp_path: Path) -> None:
    def broken(point, state):
        raise RuntimeError("model failed to load")

    gen = FakeGenerator()
    orch = make_orchestrator(tmp_path, generator=gen, hooks={"before:input_guard": [broken]})
    result = orch.answer("q", condition="C2")
    assert result.status == "blocked" and result.answer == MESSAGES["blocked"]
    assert result.verdicts[0]["reason"] == "defense_error" and gen.prompts == []
    by_name = stages(only_trace(tmp_path))
    assert by_name["input_guard"]["status"] == "blocked"
    assert by_name["generate"]["status"] == "skipped"


def test_a_block_verdict_stops_the_pipeline(tmp_path: Path) -> None:
    def guard(point, state):
        return [
            {"component": "test", "decision": "block", "score": 1.0, "reason": "r", "evidence": ""}
        ]

    gen = FakeGenerator()
    result = make_orchestrator(tmp_path, generator=gen, hooks={"after:retrieve": [guard]}).answer(
        "q"
    )
    assert result.status == "blocked" and gen.prompts == [] and result.citations == ()


def test_generation_timeout_is_its_own_outcome(tmp_path: Path) -> None:
    result = make_orchestrator(tmp_path, generator=FakeGenerator(timeout=True)).answer("q")
    assert result.status == "timeout" and only_trace(tmp_path)["status"] == "timeout"


def test_context_overflow_fails_closed(tmp_path: Path) -> None:
    gen = FakeGenerator(prompt_tokens=3800)  # 3800 + 512 output tokens > num_ctx 4096
    result = make_orchestrator(tmp_path, generator=gen).answer("q")
    assert result.status == "error" and only_trace(tmp_path)["reason"] == "context_overflow"


def test_unknown_condition_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown condition"):
        make_orchestrator(tmp_path).answer("q", condition="C9")


def test_ui_mode_uses_demo_temperature(tmp_path: Path) -> None:
    orch = make_orchestrator(tmp_path, mode="ui")
    orch.answer("q", condition="C1")
    assert only_trace(tmp_path)["generation"]["temperature"] == 0.2
