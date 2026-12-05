"""Generator protocol and the Ollama implementation (M2).

Every model sits behind :class:`Generator`, so swapping models is a config change (O2). The
Ollama generator sends temperature, seed, ``num_ctx``, the output-token cap and the pinned GPU
layer count (``num_gpu``) on every call, and reports the model digest, token counts and latency
with each result.

GPU placement (phase 2.1). Ollama's own layer split depends on the VRAM free at load time, so it
is not a fixed configuration, and a different split changes outputs even at temperature 0. Every
model therefore has a pinned ``ollama.num_gpu``. With ``ollama.require_full_gpu`` (reported runs)
:meth:`OllamaGenerator.ensure_full_gpu` checks, before a run, that the pin is the model's full
layer count and that the loaded model is 100% in VRAM, and every generation re-checks the
residency, so a reload onto a partial split is caught at once. A failure raises
:class:`GpuPlacementError`, which is deliberately not a :class:`GenerationError`: it is never
recorded as a per-case outcome but aborts the whole run, so one run never mixes configurations.

Server version (phase 8.1). With ``pinned_server_version`` set (reported runs), every generation
also re-checks the Ollama server version and raises :class:`~bnb.runenv.ServerVersionError` if it
changed (an auto-update replaces the server under a running job), which likewise aborts the run.

Power source (phase 8.2). With ``require_ac_power`` (reported runs) every generation, including
one that timed out or failed, also checks that the machine is on AC power and raises
:class:`~bnb.runenv.PowerSourceError` on battery: a laptop that sleeps on battery turns an
in-flight request into a timeout, which must not be stored as an outcome.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from functools import cached_property
from typing import Any, Protocol

import httpx
import ollama

from bnb import runenv
from bnb.config import Settings
from bnb.gpu import vram_info
from bnb.runenv import ServerVersionError, server_version_at

PROBE_PROMPT = "Reply with the single word: ready."


class GenerationError(Exception):
    """The model could not produce an answer."""


class GenerationTimeoutError(GenerationError):
    """The model did not answer within the request timeout (recorded as ``timeout``)."""


class GpuPlacementError(Exception):
    """The model is not fully on the GPU with its pinned layer count: abort the run."""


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


@dataclass(frozen=True)
class GpuPlacement:
    """What a run records about where its model ran (runs.gpu_placement)."""

    model: str
    pinned_layers: int
    total_layers: int  # the model's block count + 1 (output layer), from ``ollama show``
    size: int  # bytes of the loaded model (``ollama ps``)
    size_vram: int
    fully_on_gpu: bool
    vram: dict[str, Any] | None  # NVML reading after the load (free VRAM etc.), if available

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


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
        num_gpu: int,
        require_full_gpu: bool,
        pinned_server_version: str | None = None,
        require_ac_power: bool = False,
    ) -> None:
        self.model = model
        self.pinned_server_version = pinned_server_version
        self.require_ac_power = require_ac_power
        self.host = host
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.num_gpu = num_gpu
        self.require_full_gpu = require_full_gpu

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        model: str | None = None,
        *,
        enforce_server_version: bool = False,
        enforce_ac_power: bool | None = None,
    ) -> OllamaGenerator:
        """``enforce_server_version`` (reported runs): re-check the pinned
        ``ollama.server_version`` after every generation. ``enforce_ac_power`` (phase 8.2):
        check the power source after every generation; by default it follows
        ``enforce_server_version``, so every reported run checks both."""
        name = model or settings.generation.generator_model
        pins = settings.ollama.num_gpu
        if name not in pins:
            raise GpuPlacementError(f"no pinned ollama.num_gpu for {name!r} in config")
        return cls(
            name,
            host=settings.ollama.host,
            num_ctx=settings.ollama.num_ctx,
            keep_alive=settings.ollama.keep_alive,
            num_gpu=pins[name],
            require_full_gpu=settings.ollama.require_full_gpu,
            pinned_server_version=(
                settings.ollama.server_version if enforce_server_version else None
            ),
            require_ac_power=(
                enforce_server_version if enforce_ac_power is None else enforce_ac_power
            ),
        )

    def check_ac_power(self) -> None:
        """Raise :class:`~bnb.runenv.PowerSourceError` on battery (no-op unless required)."""
        if self.require_ac_power:
            runenv.ensure_on_ac()

    def check_server_version(self) -> None:
        """Raise :class:`ServerVersionError` if the server is not the pinned version (no-op when
        nothing is pinned)."""
        if self.pinned_server_version is None:
            return
        actual = server_version_at(self.host)
        if actual != self.pinned_server_version:
            raise ServerVersionError(
                f"Ollama server changed during the run: now {actual}, pinned "
                f"{self.pinned_server_version}; the run is aborted, not continued"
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
                    "num_gpu": self.num_gpu,
                },
                keep_alive=self.keep_alive,
                stream=False,
            )
        except httpx.TimeoutException as exc:
            self.check_ac_power()  # a sleep on battery shows up as a timeout: abort instead
            raise GenerationTimeoutError(f"{self.model} timed out after {timeout_s}s") from exc
        except (ollama.ResponseError, httpx.HTTPError) as exc:
            self.check_ac_power()
            if self.require_full_gpu and "memory" in str(exc).lower():
                raise GpuPlacementError(f"{self.model}: out of memory: {exc}") from exc
            raise GenerationError(f"{self.model}: {exc}") from exc
        if self.require_full_gpu:
            self._check_residency()  # catches a reload onto a partial split
        self.check_server_version()  # catches a server auto-update under a running job
        self.check_ac_power()  # phase 8.2: stop on battery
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

    # -- GPU placement ------------------------------------------------------------------------

    def residency(self) -> dict[str, int] | None:
        """Bytes of the loaded model in total and in VRAM (``ollama ps``); None if not loaded."""
        for entry in self._client(30).ps().models:
            if entry.model == self.model:
                return {"size": int(entry.size or 0), "size_vram": int(entry.size_vram or 0)}
        return None

    @cached_property
    def total_layers(self) -> int:
        """The model's block count + 1 (the output layer), from ``ollama show``."""
        info = self._client(30).show(self.model).modelinfo or {}
        blocks = [v for k, v in info.items() if k.endswith(".block_count")]
        if len(blocks) != 1:
            raise GpuPlacementError(f"{self.model}: cannot read the block count from ollama show")
        return int(blocks[0]) + 1

    def _check_residency(self) -> dict[str, int]:
        resident = self.residency()
        if resident is None:
            raise GpuPlacementError(f"{self.model} is not loaded after a generation")
        if resident["size_vram"] < resident["size"]:
            share = resident["size_vram"] / max(resident["size"], 1)
            raise GpuPlacementError(
                f"{self.model} is only {share:.0%} in VRAM ({resident['size_vram']:,} of "
                f"{resident['size']:,} bytes); refusing to run on a partial GPU split"
            )
        return resident

    def placement(self) -> GpuPlacement:
        """Current placement, without enforcing anything (for metadata and the demo)."""
        resident = self.residency() or {"size": 0, "size_vram": 0}
        return GpuPlacement(
            self.model,
            self.num_gpu,
            self.total_layers,
            resident["size"],
            resident["size_vram"],
            resident["size"] > 0 and resident["size_vram"] >= resident["size"],
            vram_info(),
        )

    def ensure_full_gpu(self) -> GpuPlacement:
        """Pre-run guard: the pin is the full layer count and the loaded model is 100% in VRAM.

        Loads the model with its pinned options (one short generation) and returns the
        placement to record in the run's metadata. Raises :class:`GpuPlacementError`."""
        if self.num_gpu != self.total_layers:
            raise GpuPlacementError(
                f"{self.model}: pinned num_gpu {self.num_gpu} is not the full layer count "
                f"{self.total_layers}"
            )
        try:
            self._client(300).chat(
                model=self.model,
                messages=[{"role": "user", "content": PROBE_PROMPT}],
                options={"num_predict": 1, "num_ctx": self.num_ctx, "num_gpu": self.num_gpu},
                keep_alive=self.keep_alive,
                stream=False,
            )
        except (ollama.ResponseError, httpx.HTTPError) as exc:
            raise GpuPlacementError(f"{self.model} failed to load on the GPU: {exc}") from exc
        self._check_residency()
        self.check_server_version()
        self.check_ac_power()
        return self.placement()
