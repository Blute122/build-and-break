"""Phase 8.2: reported runs check the power source before they start (so on every resume) and
after every generation, record it with every row, and stop at the current case on battery."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from bnb import runenv
from bnb.config import get_settings
from bnb.eval import benchmark as bench_mod
from bnb.eval import llm_judge
from bnb.eval import runner as runner_mod
from bnb.eval.benchmark import BenchItem, run_benchmark
from bnb.rag.generator import GenerationTimeoutError, OllamaGenerator, Prompt
from bnb.runenv import PowerSourceError, ensure_on_ac
from bnb.store.db import connect
from tests.rag.fakes import FakeGenerator, make_orchestrator

SETTINGS = get_settings()
AC = {"ac": "plugged in", "battery_percent": 100, "battery_saver": False}
BATTERY = {"ac": "on battery", "battery_percent": 80, "battery_saver": False}
UNKNOWN = {"ac": "unknown", "battery_percent": None, "battery_saver": None}


def _power(monkeypatch, status) -> None:
    monkeypatch.setattr(runenv, "power_status", lambda: dict(status))


# -- the check --------------------------------------------------------------------------------


def test_ensure_on_ac_stops_only_on_battery(monkeypatch) -> None:
    _power(monkeypatch, AC)
    assert ensure_on_ac()["ac"] == "plugged in"
    _power(monkeypatch, UNKNOWN)  # no battery API: passes, and is recorded as "unknown"
    assert ensure_on_ac()["ac"] == "unknown"
    _power(monkeypatch, BATTERY)
    with pytest.raises(PowerSourceError, match=r"on battery \(80%\).*resumable"):
        ensure_on_ac()


# -- after every generation (the generator) -----------------------------------------------------


class _Client:
    def __init__(self, fail: Exception | None = None) -> None:
        self.fail = fail

    def chat(self, **_kw):
        if self.fail:
            raise self.fail
        return SimpleNamespace(
            message=SimpleNamespace(content="ok"),
            prompt_eval_count=1,
            eval_count=1,
            load_duration=0,
            done_reason="stop",
        )


def _generator(require: bool, fail: Exception | None = None) -> OllamaGenerator:
    gen = OllamaGenerator(
        "llama3.1:8b",
        host="http://127.0.0.1:11434",
        num_ctx=4096,
        keep_alive="5m",
        num_gpu=33,
        require_full_gpu=False,
        require_ac_power=require,
    )
    gen.__dict__["digest"] = "sha-test"
    gen._client = lambda _timeout: _Client(fail)  # type: ignore[method-assign]
    return gen


def _generate(gen: OllamaGenerator):
    return gen.generate(Prompt("s", "u"), temperature=0.0, seed=11, max_tokens=8, timeout_s=1)


def test_a_generation_on_battery_stops_the_run(monkeypatch) -> None:
    _power(monkeypatch, AC)
    assert _generate(_generator(True)).text == "ok"
    _power(monkeypatch, BATTERY)
    with pytest.raises(PowerSourceError):
        _generate(_generator(True))
    assert _generate(_generator(False)).text == "ok"  # not a reported run: no check


def test_a_timeout_on_battery_is_a_stop_not_a_timeout_outcome(monkeypatch) -> None:
    """The reporting benchmark slept on battery mid-request: that must not be stored."""
    timeout = httpx.ReadTimeout("slept")
    _power(monkeypatch, BATTERY)
    with pytest.raises(PowerSourceError):
        _generate(_generator(True, fail=timeout))
    _power(monkeypatch, AC)  # a real timeout on AC stays a timeout
    with pytest.raises(GenerationTimeoutError):
        _generate(_generator(True, fail=timeout))


def test_reported_generators_enforce_ac_power_by_default() -> None:
    assert OllamaGenerator.from_settings(SETTINGS).require_ac_power is False
    assert OllamaGenerator.from_settings(SETTINGS, enforce_server_version=True).require_ac_power
    gen = OllamaGenerator.from_settings(
        SETTINGS, enforce_server_version=True, enforce_ac_power=False
    )
    assert gen.require_ac_power is False
    assert llm_judge.judge_generator(SETTINGS, "mistral:7b", "llama3.1:8b").require_ac_power


def test_power_after_generation_records_and_stops(monkeypatch) -> None:
    _power(monkeypatch, AC)
    assert runner_mod.power_after_generation(True) == "plugged in"
    _power(monkeypatch, BATTERY)
    assert runner_mod.power_after_generation(False) == "on battery"  # recorded only
    with pytest.raises(PowerSourceError):
        runner_mod.power_after_generation(True)


# -- the runs: before the start (so every resume), after every row, resumable -------------------


def _settings(tmp_path: Path):
    paths = SETTINGS.paths.model_copy(
        update={"db_path": tmp_path / "m.sqlite", "runs_dir": tmp_path}
    )
    return SETTINGS.model_copy(update={"paths": paths})


ITEMS = [
    BenchItem("cybermetric-80", f"cm-{i}", "Q?\n\nOptions:\nA) a", "mcq", "B", False)
    for i in range(3)
]


def _bench(tmp_path: Path, settings, run_id: str | None = None, generator=None):
    orch = make_orchestrator(tmp_path, generator=generator or FakeGenerator("Answer: B\nx [S1]."))
    return run_benchmark(
        settings, ITEMS, conditions=("C1",), suite="t", split="dev", orchestrator=orch,
        run_id=run_id, enforce_ac_power=True,
    )  # fmt: skip


def _rows(settings, run_id: str):
    conn = connect(settings.paths.resolve(settings.paths.db_path))
    try:
        status = conn.execute("SELECT status FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        rows = conn.execute(
            "SELECT item_id, power_ac FROM benchmark_results WHERE run_id = ? ORDER BY item_id",
            (run_id,),
        ).fetchall()
        return status["status"], [tuple(r) for r in rows]
    finally:
        conn.close()


def test_a_benchmark_stops_at_the_current_item_and_resumes(tmp_path, monkeypatch) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(bench_mod, "ollama_server_version", lambda _s: "0.40.19")
    _power(monkeypatch, AC)
    calls = []

    def reply(_prompt):
        calls.append(1)
        if len(calls) == 2:  # unplugged during the second item's generation
            _power(monkeypatch, BATTERY)
        return "Answer: B\nx [S1]."

    with pytest.raises(PowerSourceError):
        _bench(tmp_path, settings, "r1", FakeGenerator(reply))
    status, rows = _rows(settings, "r1")
    assert status == "aborted"
    assert rows == [("cm-0", "plugged in")]  # the second item was not stored
    with pytest.raises(PowerSourceError):  # still on battery: a resume does not start
        _bench(tmp_path, settings, "r1")
    assert _rows(settings, "r1")[1] == rows  # nothing ran
    _power(monkeypatch, AC)
    run = _bench(tmp_path, settings, "r1")
    assert (run.executed, run.skipped, run.status) == (2, 1, "complete")
    assert [p for _, p in _rows(settings, "r1")[1]] == ["plugged in"] * 3


def test_runs_without_enforcement_record_the_power_source(tmp_path, monkeypatch) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(bench_mod, "ollama_server_version", lambda _s: "0.40.19")
    _power(monkeypatch, BATTERY)
    orch = make_orchestrator(tmp_path, generator=FakeGenerator("Answer: B\nx [S1]."))
    run = run_benchmark(
        settings, ITEMS[:1], conditions=("C1",), suite="t", split="dev", orchestrator=orch
    )  # injected orchestrator (tests): not enforced by default
    assert _rows(settings, run.run_id)[1] == [("cm-0", "on battery")]
