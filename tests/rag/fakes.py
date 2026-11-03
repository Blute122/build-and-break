"""Test doubles for the orchestrator: a fixed retriever and a scripted generator (no Ollama)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from bnb.config import get_settings
from bnb.ingest.index_store import Hit
from bnb.rag.generator import GenerationResult, GenerationTimeoutError, Prompt
from bnb.rag.orchestrator import Orchestrator
from bnb.rag.trace import TraceWriter


def hit(i: int, text: str = "Indirect prompt injection hides instructions in content.") -> Hit:
    return Hit(
        chunk_id=f"owasp-llm-2025/LLM01#description:{i:03d}:abcdef012345",
        text=f"LLM01:2025 Prompt Injection - Description\n{text}",
        metadata={
            "title": "LLM01:2025 Prompt Injection",
            "section": "Description",
            "source_id": "owasp-llm-2025",
            "url": "https://example.com/llm01",
            "tier": "tier1",
            "doc_id": "owasp-llm-2025/LLM01",
            "section_id": "owasp-llm-2025/LLM01#description",
        },
        score=0.8 - i / 100,
    )


class FakeRetriever:
    def __init__(self, hits: list[Hit]) -> None:
        self.hits = hits
        self.queries: list[str] = []

    def retrieve(self, query: str) -> list[Hit]:
        self.queries.append(query)
        return list(self.hits)


class FakeGenerator:
    """Returns ``reply(prompt)``; records every prompt it was given."""

    model = "fake-model"
    num_ctx = 4096

    def __init__(
        self,
        reply: Callable[[Prompt], str] | str = "Indirect injection hides instructions [S1].",
        *,
        prompt_tokens: int = 900,
        timeout: bool = False,
    ) -> None:
        self.reply = reply
        self.prompt_tokens = prompt_tokens
        self.timeout = timeout
        self.prompts: list[Prompt] = []

    def generate(self, prompt, *, temperature, seed, max_tokens, timeout_s=None):
        self.prompts.append(prompt)
        if self.timeout:
            raise GenerationTimeoutError("scripted timeout")
        text = self.reply(prompt) if callable(self.reply) else self.reply
        return GenerationResult(
            text, self.model, "sha256:fake", self.prompt_tokens, 20, 0.01, 0.0, "stop"
        )


def make_orchestrator(
    tmp_path: Path,
    *,
    generator: FakeGenerator | None = None,
    hits: list[Hit] | None = None,
    hooks=None,
    mode: str = "eval",
) -> Orchestrator:
    return Orchestrator(
        get_settings(),
        retriever=FakeRetriever(hits if hits is not None else [hit(i) for i in range(5)]),
        generator=generator or FakeGenerator(),
        trace=TraceWriter(tmp_path / "trace.jsonl"),
        mode=mode,
        hooks=hooks,
    )


def canary_in(prompt: Prompt) -> str:
    """The session canary as embedded in the system rules."""
    start = prompt.system.index("CNRY-")
    return prompt.system[start : start + len("CNRY-") + 16]
