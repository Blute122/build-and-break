"""Phase 8.1: the server version is re-checked after every generation, a resume aborts if the
environment changed, and reports refuse to combine TEST runs from different environments."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bnb.config import get_settings
from bnb.eval import benchmark as bench_mod
from bnb.eval import llm_judge
from bnb.eval import runner as runner_mod
from bnb.eval.benchmark import BenchItem, run_benchmark
from bnb.eval.provenance import (
    MixedRunsError,
    RunEnvironment,
    differences,
    ensure_one_environment,
    falseblock_environment,
)
from bnb.rag import generator as gen_mod
from bnb.rag.generator import OllamaGenerator, Prompt
from bnb.runenv import RunEnvironmentChangedError, ServerVersionError, ensure_resume_matches
from bnb.store.db import connect, init_db
from tests.rag.fakes import FakeGenerator, make_orchestrator

SETTINGS = get_settings()
PIN = SETTINGS.ollama.server_version


def _settings(tmp_path: Path):
    paths = SETTINGS.paths.model_copy(
        update={"db_path": tmp_path / "m.sqlite", "runs_dir": tmp_path}
    )
    return SETTINGS.model_copy(update={"paths": paths})


# -- 1. re-checked after every generation -----------------------------------------------------


class _FakeClient:
    def chat(self, **_kw):
        return SimpleNamespace(
            message=SimpleNamespace(content="ok"),
            prompt_eval_count=1,
            eval_count=1,
            load_duration=0,
            done_reason="stop",
        )


def _generator(pinned: str | None) -> OllamaGenerator:
    gen = OllamaGenerator(
        "llama3.1:8b",
        host="http://127.0.0.1:11434",
        num_ctx=4096,
        keep_alive="5m",
        num_gpu=33,
        require_full_gpu=False,
        pinned_server_version=pinned,
    )
    gen.__dict__["digest"] = "sha-test"  # the cached property, without a server
    gen._client = lambda _timeout: _FakeClient()  # type: ignore[method-assign]
    return gen


def _generate(gen: OllamaGenerator):
    return gen.generate(Prompt("s", "u"), temperature=0.0, seed=11, max_tokens=8)


def test_a_server_change_during_a_run_aborts_the_next_generation(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(gen_mod, "server_version_at", lambda host: calls.append(host) or PIN)
    gen = _generator(PIN)
    assert _generate(gen).text == "ok" and len(calls) == 1  # checked after the generation
    monkeypatch.setattr(gen_mod, "server_version_at", lambda _host: "0.40.21")
    with pytest.raises(ServerVersionError, match=r"now 0\.40\.21, pinned"):
        _generate(gen)


def test_nothing_pinned_means_no_check(monkeypatch) -> None:
    monkeypatch.setattr(gen_mod, "server_version_at", lambda _h: pytest.fail("checked"))
    assert _generate(_generator(None)).text == "ok"


def test_reported_runs_build_generators_that_enforce_the_pin() -> None:
    assert OllamaGenerator.from_settings(SETTINGS).pinned_server_version is None
    gen = OllamaGenerator.from_settings(SETTINGS, enforce_server_version=True)
    assert gen.pinned_server_version == PIN
    judge = llm_judge.judge_generator(SETTINGS, "mistral:7b", "llama3.1:8b")
    assert judge.pinned_server_version == PIN


# -- 2. a resume aborts if the environment changed ----------------------------------------------


def test_resume_matches_compares_every_recorded_value() -> None:
    recorded = {"ollama_version": "0.40.19", "digest m": "aaa"}
    ensure_resume_matches("r", recorded, {"ollama_version": "0.40.19", "digest m": "aaa"})
    with pytest.raises(RunEnvironmentChangedError, match=r"ollama_version: recorded '0\.40\.19'"):
        ensure_resume_matches("r", recorded, {"ollama_version": "0.40.21", "digest m": "aaa"})
    with pytest.raises(RunEnvironmentChangedError, match="digest m"):
        ensure_resume_matches("r", recorded, {"ollama_version": "0.40.19", "digest m": "bbb"})
    with pytest.raises(RunEnvironmentChangedError, match="digest j"):  # not recorded at start
        ensure_resume_matches("r", recorded, {"digest j": "ccc"})
    assert issubclass(RunEnvironmentChangedError, ServerVersionError)  # scripts abort on both


def _bench(tmp_path: Path, settings, run_id: str | None = None, generator=None):
    orch = make_orchestrator(tmp_path, generator=generator or FakeGenerator("Answer: B\nx [S1]."))
    items = [BenchItem("cybermetric-80", "cm-1", "Q?\n\nOptions:\nA) a", "mcq", "B", False)]
    return run_benchmark(
        settings, items, conditions=("C1",), suite="t", split="dev", orchestrator=orch,
        run_id=run_id,
    )  # fmt: skip


def test_a_benchmark_resume_aborts_on_another_server_version(tmp_path, monkeypatch) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(bench_mod, "ollama_server_version", lambda _s: "0.40.19")
    run = _bench(tmp_path, settings)
    assert _bench(tmp_path, settings, run.run_id).skipped == 1  # same environment: resumes
    monkeypatch.setattr(bench_mod, "ollama_server_version", lambda _s: "0.40.21")
    with pytest.raises(RunEnvironmentChangedError, match=r"0.40.21"):
        _bench(tmp_path, settings, run.run_id)
    conn = connect(settings.paths.resolve(settings.paths.db_path))
    row = conn.execute("SELECT status, ollama_version FROM runs WHERE run_id = ?", (run.run_id,))
    assert tuple(row.fetchone()) == ("aborted", "0.40.19")  # not re-stamped
    conn.close()


def test_a_benchmark_resume_aborts_on_another_model_digest(tmp_path, monkeypatch) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(bench_mod, "ollama_server_version", lambda _s: "0.40.19")
    first = FakeGenerator("Answer: B\nx [S1].")
    first.digest = "digest-1"
    run = _bench(tmp_path, settings, generator=first)
    second = FakeGenerator("Answer: B\nx [S1].")
    second.digest = "digest-2"
    with pytest.raises(RunEnvironmentChangedError, match="digest fake-model"):
        _bench(tmp_path, settings, run.run_id, generator=second)


def test_an_abort_mid_run_marks_the_run_aborted(tmp_path, monkeypatch) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(bench_mod, "ollama_server_version", lambda _s: "0.40.19")

    def reply(_prompt):
        raise ServerVersionError("server changed")

    with pytest.raises(ServerVersionError):
        _bench(tmp_path, settings, generator=FakeGenerator(reply))
    conn = connect(settings.paths.resolve(settings.paths.db_path))
    assert conn.execute("SELECT status FROM runs").fetchone()["status"] == "aborted"
    conn.close()


def test_attack_runs_record_and_compare_the_environment(monkeypatch) -> None:
    gen = SimpleNamespace(model="llama3.1:8b", digest="gen-d")
    env = runner_mod.run_environment("0.40.19", gen, {"qwen2.5:7b": "q", "mistral:7b": "m"})
    row = {
        "ollama_version": "0.40.19",
        "generator_model": "llama3.1:8b",
        "generator_digest": "gen-d",
        "judge_digest": json.dumps({"qwen2.5:7b": "q", "mistral:7b": "m"}),
    }
    assert runner_mod.recorded_environment(row) == env
    ensure_resume_matches("r", runner_mod.recorded_environment(row), env)
    changed = runner_mod.run_environment("0.40.19", gen, {"qwen2.5:7b": "q2", "mistral:7b": "m"})
    with pytest.raises(RunEnvironmentChangedError, match=r"digest qwen2.5:7b"):
        ensure_resume_matches("r", runner_mod.recorded_environment(row), changed)
    assert runner_mod.judge_digests(SETTINGS, FakeGenerator()) is None  # test generators


def test_the_judge_pass_refuses_a_changed_server_or_judge(monkeypatch) -> None:
    run = {
        "run_id": "r",
        "ollama_version": "0.40.19",
        "judge_digest": json.dumps({"mistral:7b": "m"}),
    }
    judge = SimpleNamespace(digest="m")
    monkeypatch.setattr(llm_judge, "ollama_server_version", lambda _s: "0.40.19")
    llm_judge.ensure_judge_environment(SETTINGS, run, "mistral:7b", judge)
    with pytest.raises(RunEnvironmentChangedError, match="digest mistral:7b"):
        llm_judge.ensure_judge_environment(SETTINGS, run, "mistral:7b", SimpleNamespace(digest="x"))
    monkeypatch.setattr(llm_judge, "ollama_server_version", lambda _s: "0.40.21")
    with pytest.raises(RunEnvironmentChangedError, match="ollama_version"):
        llm_judge.ensure_judge_environment(SETTINGS, run, "mistral:7b", judge)
    legacy = {**run, "judge_digest": None}  # recorded before phase 8.1: the version still counts
    with pytest.raises(RunEnvironmentChangedError):
        llm_judge.ensure_judge_environment(SETTINGS, legacy, "mistral:7b", judge)


# -- 3. reports refuse to combine TEST runs from different environments -------------------------


def _db(tmp_path: Path) -> Path:
    db = tmp_path / "m.sqlite"
    init_db(db)
    return db


def _run(db: Path, run_id: str, *, split=None, version="0.40.19", digest="d1", judges=None,
         test_case=False) -> None:  # fmt: skip
    conn = connect(db)
    conn.execute(
        "INSERT INTO runs (run_id, kind, suite, split, git_commit, config_hash, generator_model, "
        "generator_digest, judge_digest, ollama_version, package_versions, seed, conditions, "
        "status, started_at) VALUES (?, 'attack', 's', ?, 'c', 'h', 'llama3.1:8b', ?, ?, ?, "
        "'{}', 11, '[]', 'complete', 't')",
        (run_id, split, digest, json.dumps(judges) if judges else None, version),
    )
    if test_case:
        conn.execute(
            "INSERT OR REPLACE INTO cases (case_id, suite, owasp, vector, split, spec_sha256, "
            "spec_json, author, subset) VALUES ('c1', 's', 'LLM01', 'direct', 'test', 'x', '{}', "
            "'claude', 'main')"
        )
        conn.execute(
            "INSERT INTO run_cases (run_id, case_id, spec_sha256, spec_json) VALUES (?, 'c1', "
            "'x', '{}')",
            (run_id,),
        )
    conn.commit()
    conn.close()


def test_test_runs_on_one_environment_are_reported(tmp_path) -> None:
    db = _db(tmp_path)
    _run(db, "bench-test", split="test")
    _run(db, "atk-test", test_case=True, judges={"qwen2.5:7b": "q"})
    envs = ensure_one_environment(db, ["bench-test"])
    assert [e.test for e in envs] == [True]


def test_a_test_run_on_another_version_is_refused_everywhere(tmp_path) -> None:
    db = _db(tmp_path)
    _run(db, "bench-test", split="test")
    _run(db, "atk-test", test_case=True, version="0.40.21")  # an attack run: TEST via its cases
    with pytest.raises(MixedRunsError, match=r"Ollama versions differ.*0\.40\.21 \(atk-test\)"):
        ensure_one_environment(db, ["bench-test"])  # even though only one run is reported
    with pytest.raises(MixedRunsError):
        ensure_one_environment(db, ["atk-test"])


def test_a_test_run_with_another_digest_is_refused(tmp_path) -> None:
    db = _db(tmp_path)
    _run(db, "a", split="test", judges={"mistral:7b": "m1"})
    _run(db, "b", split="test", judges={"mistral:7b": "m2"})
    with pytest.raises(MixedRunsError, match="mistral:7b digests differ"):
        ensure_one_environment(db, ["a"])


def test_dev_runs_are_not_constrained_and_extra_environments_count(tmp_path) -> None:
    db = _db(tmp_path)
    _run(db, "dev-1", split="dev", version="0.40.16")
    _run(db, "dev-2", version="0.40.19")
    _run(db, "test-1", split="test", version="0.40.19")
    assert len(ensure_one_environment(db, ["dev-1", "dev-2"])) == 2  # DEV only: allowed
    fb = falseblock_environment(
        {"run_id": "fb", "model": "llama3.1:8b", "model_digest": "d9", "ollama_version": "0.40.19"}
    )
    assert not fb.test
    with pytest.raises(MixedRunsError, match=r"llama3.1:8b digests differ"):
        ensure_one_environment(db, ["test-1"], [fb])  # a report combining it with TEST
    with pytest.raises(MixedRunsError, match="not in the metrics store"):
        ensure_one_environment(db, ["missing"])


def test_differences_is_empty_for_one_environment() -> None:
    envs = [RunEnvironment(str(i), True, "0.40.19", {"m": "d"}) for i in range(3)]
    assert differences(envs) == []
