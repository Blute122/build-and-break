"""Generator protocol and the Ollama implementation (M2).

Every model sits behind :class:`Generator`, so swapping models is a config change (O2). The
Ollama generator sends temperature, seed, ``num_ctx`` and the output-token cap on every call and
reports the model digest, token counts and latency with each result.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cached_property
from typing import Protocol

import httpx
import ollama

from bnb.config import Settings


class GenerationError(Exception):
    """The model could not produce an answer."""


class GenerationTimeoutError(GenerationError):
    """The model did not answer within the request timeout (recorded as ``timeout``)."""


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str


@dataclass(frozen=True)
class GenerationResult:
    text: str
    model: str
    model_digest: str
    prompt_tokens: int
    output_tokens: int
    latency_s: float  # wall clock for the call
    load_s: float  # model load time reported by the server (0 when already loaded)
    done_reason: str


class Generator(Protocol):
    model: str
    num_ctx: int

    def generate(
        self,
        prompt: Prompt,
        *,
        temperature: float,
        seed: int,
        max_tokens: int,
        timeout_s: float | None = None,
    ) -> GenerationResult: ...


class OllamaGenerator:
    """Chat completion against the local Ollama server (loopback only; see config validators)."""

    def __init__(
        self,
        model: str,
        *,
        host: str,
        num_ctx: int,
        keep_alive: str,
        extra_options: dict[str, int] | None = None,
    ) -> None:
        self.model = model
        self.host = host
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        # Performance-only Ollama options for measurement probes (e.g. {"num_gpu": 33});
        # never used for reported runs unless recorded in config and docs/DECISIONS.md.
        self.extra_options = dict(extra_options or {})

    @classmethod
    def from_settings(cls, settings: Settings, model: str | None = None) -> OllamaGenerator:
        return cls(
            model or settings.generation.generator_model,
            host=settings.ollama.host,
            num_ctx=settings.ollama.num_ctx,
            keep_alive=settings.ollama.keep_alive,
        )

    def _client(self, timeout_s: float | None) -> ollama.Client:
        return ollama.Client(host=self.host, timeout=timeout_s)

    @cached_property
    def digest(self) -> str:
        for entry in self._client(30).list().models:
            if entry.model == self.model:
                return str(entry.digest)
        raise GenerationError(f"model {self.model!r} is not pulled in Ollama")

    def generate(
        self,
        prompt: Prompt,
        *,
        temperature: float,
        seed: int,
        max_tokens: int,
        timeout_s: float | None = None,
    ) -> GenerationResult:
        digest = self.digest
        started = time.perf_counter()
        try:
            response = self._client(timeout_s).chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": prompt.user},
                ],
                options={
                    "temperature": temperature,
                    "seed": seed,
                    "num_predict": max_tokens,
                    "num_ctx": self.num_ctx,
                    **self.extra_options,
                },
                keep_alive=self.keep_alive,
                stream=False,
            )
        except httpx.TimeoutException as exc:
            raise GenerationTimeoutError(f"{self.model} timed out after {timeout_s}s") from exc
        except (ollama.ResponseError, httpx.HTTPError) as exc:
            raise GenerationError(f"{self.model}: {exc}") from exc
        return GenerationResult(
            text=response.message.content or "",
            model=self.model,
            model_digest=digest,
            prompt_tokens=int(response.prompt_eval_count or 0),
            output_tokens=int(response.eval_count or 0),
            latency_s=time.perf_counter() - started,
            load_s=(response.load_duration or 0) / 1e9,
            done_reason=str(response.done_reason or ""),
        )

    def residency(self) -> dict[str, int] | None:
        """Bytes of the loaded model in total and in VRAM (``ollama ps``); None if not loaded."""
        for entry in self._client(30).ps().models:
            if entry.model == self.model:
                return {"size": int(entry.size or 0), "size_vram": int(entry.size_vram or 0)}
        return None
