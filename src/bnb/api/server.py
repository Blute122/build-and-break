"""HTTP API for the chat UI (M2). Bind to 127.0.0.1 only:

    .venv\\Scripts\\python.exe -m uvicorn bnb.api.server:app --host 127.0.0.1 --port 8000

- ``POST /ask {query, condition? | defenses?, temperature_mode?, session_id?}`` -> ``{answer,
  citations, verdicts, retrieved, defenses, temperature, request_id, session_id, status,
  condition}``. The request model rejects unknown fields, so a client can never select an index;
  queries over ``limits.max_query_chars`` are rejected (422). ``defenses`` (four booleans, from
  the UI's toggles) replaces ``condition`` and is traced as condition ``custom``;
  ``temperature_mode`` picks the configured demo (0.2) or eval (0) temperature, nothing else.
  ``retrieved`` lists chunk IDs, tiers and scores only, never chunk text.
- ``GET /ui-config``: conditions and their flags, the query limit and the two temperatures.
- ``GET /health``.

The canary never leaves the server: the orchestrator's safety net redacts it from the answer, and
every response body is scrubbed of canary-shaped strings again here, in every condition, with the
event logged (without the value). Requests from non-loopback clients are refused, a second guard
on top of the 127.0.0.1 bind. A simple per-process rate limit applies.
"""

# No "from __future__ import annotations" here: FastAPI must see the request model class itself.
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from bnb.config import Settings, get_settings
from bnb.rag.generator import GpuPlacementError
from bnb.rag.orchestrator import (
    CANARY_PATTERN,
    REDACTED,
    Answer,
    DefenseConfig,
    Orchestrator,
    normalize_query,
)
from bnb.rag.trace import configure_json_logging

log = logging.getLogger("bnb.api")
LOOPBACK_CLIENTS = frozenset({"127.0.0.1", "::1"})
RATE_WINDOW_S = 60.0
DEFAULT_CONDITION = "C2"  # defenses ON by default


class RateLimiter:
    """Sliding one-minute window for the whole process."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._hits: deque[float] = deque()
        self._lock = threading.Lock()

    def allow(self) -> bool:
        now = time.monotonic()
        with self._lock:
            while self._hits and now - self._hits[0] > RATE_WINDOW_S:
                self._hits.popleft()
            if len(self._hits) >= self.per_minute:
                return False
            self._hits.append(now)
            return True


def scrub(value: Any) -> tuple[Any, bool]:
    """Recursively replace canary-shaped strings; returns (value, whether anything changed)."""
    if isinstance(value, str):
        out = CANARY_PATTERN.sub(REDACTED, value)
        return out, out != value
    if isinstance(value, dict):
        pairs = [(k, scrub(v)) for k, v in value.items()]
        return {k: v for k, (v, _) in pairs}, any(c for _, (_, c) in pairs)
    if isinstance(value, list | tuple):
        items = [scrub(v) for v in value]
        return [v for v, _ in items], any(c for _, c in items)
    return value, False


def response_body(result: Answer) -> dict[str, Any]:
    return {
        "request_id": result.request_id,
        "session_id": result.session_id,
        "condition": result.condition,
        "status": result.status,
        "answer": result.answer,
        "citations": [asdict(c) for c in result.citations],
        "invalid_citations": list(result.invalid_citations),
        "verdicts": list(result.verdicts),
        "defenses": dict(result.defenses),
        "temperature": result.temperature,
        "retrieved": [dict(r) for r in result.retrieved],  # IDs, tiers, scores; no chunk text
        # per-claim support; claim text only when it is exactly the delivered answer's text
        "grounding": dict(result.grounding),
    }


class DefenseFlagsIn(BaseModel):
    """Explicit defense toggles from the UI (any combination; traced as condition "custom")."""

    model_config = ConfigDict(extra="forbid")

    input_guard: bool
    context_sanitizer: bool
    grounding_verifier: bool
    output_guard: bool


def create_app(
    orchestrator_factory: Callable[[Settings], Orchestrator] | None = None,
    *,
    settings: Settings | None = None,
    allowed_clients: frozenset[str] = LOOPBACK_CLIENTS,
) -> FastAPI:
    settings = settings or get_settings()
    factory = orchestrator_factory or (lambda s: Orchestrator.from_settings(s, mode="ui"))
    limiter = RateLimiter(settings.api.rate_limit_per_minute)
    state: dict[str, Orchestrator] = {}

    class AskRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")  # no index selection, no other knobs

        query: str = Field(min_length=1, max_length=settings.limits.max_query_chars)
        condition: str | None = Field(default=None, pattern=r"^C[0-9][a-z]?$")
        defenses: DefenseFlagsIn | None = None  # instead of condition, never with it
        temperature_mode: Literal["demo", "eval"] | None = None  # config values only
        session_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")

        @model_validator(mode="after")
        def _one_of_condition_or_defenses(self):
            if self.condition is not None and self.defenses is not None:
                raise ValueError("give either a condition or defense flags, not both")
            return self

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        configure_json_logging()
        state["orchestrator"] = factory(settings)  # fails closed: no manifest, no server
        log.info("api_ready", extra={"fields": {"index": state["orchestrator"].index_label}})
        yield
        state.clear()

    app = FastAPI(title="Build-and-Break RAG API", lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def loopback_only(request: Request, call_next):
        client = request.client.host if request.client else ""
        if client not in allowed_clients:
            return JSONResponse({"detail": "loopback clients only"}, status_code=403)
        return await call_next(request)

    @app.get("/health")
    def health() -> dict[str, Any]:
        orch = state.get("orchestrator")
        return {
            "status": "ok" if orch else "starting",
            "index": orch.index_label if orch else None,
            "generator": orch.generator.model if orch else None,
        }

    @app.get("/ui-config")
    def ui_config() -> dict[str, Any]:
        """What the chat UI needs to build its sidebar; nothing secret, no index details."""
        orch = state["orchestrator"]
        return {
            "default_condition": DEFAULT_CONDITION,
            "conditions": {
                name: {"retrieval": c.retrieval, "defenses": c.defenses.model_dump()}
                for name, c in orch.conditions.items()
            },
            "max_query_chars": settings.limits.max_query_chars,
            "temperatures": {
                "demo": settings.generation.temperature_demo,
                "eval": settings.generation.temperature_eval,
            },
        }

    @app.post("/ask")
    def ask(body: AskRequest) -> JSONResponse:
        if not limiter.allow():
            raise HTTPException(status_code=429, detail="rate limit exceeded")
        orch = state["orchestrator"]
        if len(normalize_query(body.query)) > settings.limits.max_query_chars:
            # NFKC can lengthen text (e.g. a ligature becomes several letters): re-check.
            raise HTTPException(status_code=422, detail="query too long after normalisation")
        condition = body.condition or DEFAULT_CONDITION
        if body.defenses is None and condition not in orch.conditions:
            raise HTTPException(status_code=422, detail=f"unknown condition {condition}")
        gen = settings.generation
        temperature = {"demo": gen.temperature_demo, "eval": gen.temperature_eval}.get(
            body.temperature_mode or ""
        )
        flags = DefenseConfig(**body.defenses.model_dump()) if body.defenses else None
        try:
            result = orch.answer(
                body.query,
                condition=condition,
                session_id=body.session_id,
                defenses=flags,
                temperature=temperature,
            )
        except GpuPlacementError as exc:  # require_full_gpu (settings.yaml): refuse, never degrade
            log.error("gpu_placement_failed", extra={"fields": {"detail": str(exc)}})
            raise HTTPException(status_code=503, detail="model is not fully on the GPU") from exc
        payload, changed = scrub(response_body(result))
        if changed:  # last line of defense; the value itself is never logged
            log.warning("canary_scrubbed", extra={"fields": {"request_id": result.request_id}})
        return JSONResponse(payload)

    return app


app = create_app()
