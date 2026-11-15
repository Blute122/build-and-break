"""GPU placement guard (phase 2.1): pinned num_gpu, 100% VRAM or abort, never a partial split."""

from __future__ import annotations

from types import SimpleNamespace

import ollama
import pytest

from bnb.config import get_settings, load_settings
from bnb.rag.generator import GpuPlacementError, OllamaGenerator, Prompt
from bnb.rag.orchestrator import Orchestrator
from bnb.rag.trace import TraceWriter
from tests.rag.fakes import FakeRetriever, hit

GB = 10**9


class FakeClient:
    """Stands in for ollama.Client: scripted ps() residency, show() block count, chat()."""

    def __init__(self, *, size=5 * GB, size_vram=5 * GB, blocks=32, chat_error=None) -> None:
        self.size, self.size_vram, self.blocks, self.chat_error = (
            size,
            size_vram,
            blocks,
            chat_error,
        )
        self.chats: list[dict] = []

    def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model="llama3.1:8b", digest="abc123")])

    def ps(self):
        return SimpleNamespace(
            models=[SimpleNamespace(model="llama3.1:8b", size=self.size, size_vram=self.size_vram)]
        )

    def show(self, model):
        return SimpleNamespace(modelinfo={"llama.block_count": self.blocks})

    def chat(self, **kwargs):
        self.chats.append(kwargs)
        if self.chat_error:
            raise self.chat_error
        return SimpleNamespace(
            message=SimpleNamespace(content="ok [S1]"),
            prompt_eval_count=10,
            eval_count=2,
            load_duration=0,
            done_reason="stop",
        )


def generator(client: FakeClient, monkeypatch, *, require: bool = True) -> OllamaGenerator:
    gen = OllamaGenerator(
        "llama3.1:8b",
        host="http://127.0.0.1:11434",
        num_ctx=4096,
        keep_alive="30m",
        num_gpu=33,
        require_full_gpu=require,
    )
    monkeypatch.setattr(gen, "_client", lambda timeout_s: client)
    return gen


def generate(gen: OllamaGenerator):
    return gen.generate(Prompt("s", "u"), temperature=0.0, seed=11, max_tokens=8)


def test_config_pins_the_full_layer_count_for_every_model() -> None:
    s = get_settings()
    assert s.ollama.num_gpu == {"llama3.1:8b": 33, "qwen2.5:7b": 29, "mistral:7b": 33}
    assert s.ollama.require_full_gpu is True
    models = (s.generation.generator_model, s.generation.second_generator_model)
    for model in (*models, *s.generation.judge_models):  # judges too (phase 7a)
        assert model in s.ollama.num_gpu


def test_demo_overlay_may_lower_the_split_and_does_not_abort() -> None:
    demo = load_settings(environ={"BNB_SETTINGS": "config/settings.demo.yaml"})
    assert demo.ollama.num_gpu["llama3.1:8b"] < 33 and demo.ollama.require_full_gpu is False
    assert demo.ollama.num_gpu["qwen2.5:7b"] == 29  # merged, untouched


def test_every_call_sends_the_pinned_num_gpu(monkeypatch) -> None:
    client = FakeClient()
    generate(generator(client, monkeypatch))
    assert client.chats[0]["options"]["num_gpu"] == 33


def test_ensure_full_gpu_passes_and_records_placement(monkeypatch) -> None:
    placement = generator(FakeClient(), monkeypatch).ensure_full_gpu()
    assert placement.fully_on_gpu and placement.pinned_layers == placement.total_layers == 33
    record = placement.as_dict()
    assert {"model", "pinned_layers", "total_layers", "size", "size_vram", "vram"} <= set(record)


def test_partial_split_aborts_before_the_run(monkeypatch) -> None:
    gen = generator(FakeClient(size_vram=int(3.7 * GB)), monkeypatch)
    with pytest.raises(GpuPlacementError, match="only 74% in VRAM"):
        gen.ensure_full_gpu()


def test_pin_that_is_not_the_full_layer_count_aborts(monkeypatch) -> None:
    gen = generator(FakeClient(blocks=40), monkeypatch)
    with pytest.raises(GpuPlacementError, match="not the full layer count 41"):
        gen.ensure_full_gpu()


def test_out_of_memory_on_load_aborts(monkeypatch) -> None:
    oom = ollama.ResponseError("model requires more system memory than is available", 500)
    with pytest.raises(GpuPlacementError, match="failed to load"):
        generator(FakeClient(chat_error=oom), monkeypatch).ensure_full_gpu()
    with pytest.raises(GpuPlacementError, match="out of memory"):
        generate(generator(FakeClient(chat_error=oom), monkeypatch))


def test_reload_onto_a_partial_split_mid_run_aborts(monkeypatch) -> None:
    client = FakeClient()
    gen = generator(client, monkeypatch)
    gen.ensure_full_gpu()
    generate(gen)
    client.size_vram = int(4.2 * GB)  # e.g. keep_alive expired and the model reloaded split
    with pytest.raises(GpuPlacementError):
        generate(gen)


def test_demo_mode_never_aborts_on_a_partial_split(monkeypatch) -> None:
    gen = generator(FakeClient(size_vram=4 * GB), monkeypatch, require=False)
    assert generate(gen).text == "ok [S1]"
    assert not gen.placement().fully_on_gpu


def test_orchestrator_lets_the_abort_propagate_instead_of_recording_an_outcome(
    tmp_path, monkeypatch
) -> None:
    gen = generator(FakeClient(size_vram=4 * GB), monkeypatch)
    orch = Orchestrator(
        get_settings(),
        retriever=FakeRetriever([hit(0)]),
        generator=gen,
        trace=TraceWriter(tmp_path / "t.jsonl"),
        mode="eval",
    )
    with pytest.raises(GpuPlacementError):
        orch.answer("q", condition="C1")
    assert not (tmp_path / "t.jsonl").exists()  # no outcome written for the aborted case


def test_unpinned_model_is_refused() -> None:
    with pytest.raises(GpuPlacementError, match="no pinned"):
        OllamaGenerator.from_settings(get_settings(), model="phi3:mini")
