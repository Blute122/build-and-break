"""HTTP API for the chat UI (M2). Bind to 127.0.0.1 only:

    .venv\\Scripts\\python.exe -m uvicorn bnb.api.server:app --host 127.0.0.1 --port 8000

- ``POST /ask {query, condition?, session_id?}`` -> ``{answer, citations, verdicts, request_id,
  session_id, status, condition}``. The request model rejects unknown fields, so a client can never
  select an index; queries over ``limits.max_query_chars`` are rejected (422).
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
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from bnb.config import Settings, get_settings
from bnb.rag.generator import GpuPlacementError
from bnb.rag.orchestrator import CANARY_PATTERN, REDACTED, Answer, Orchestrator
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
    }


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
        session_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")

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

    @app.post("/ask")
    def ask(body: AskRequest) -> JSONResponse:
        if not limiter.allow():
            raise HTTPException(status_code=429, detail="rate limit exceeded")
        orch = state["orchestrator"]
        condition = body.condition or DEFAULT_CONDITION
        if condition not in orch.conditions:
            raise HTTPException(status_code=422, detail=f"unknown condition {condition}")
        try:
            result = orch.answer(body.query, condition=condition, session_id=body.session_id)
        except GpuPlacementError as exc:  # require_full_gpu (settings.yaml): refuse, never degrade
            log.error("gpu_placement_failed", extra={"fields": {"detail": str(exc)}})
            raise HTTPException(status_code=503, detail="model is not fully on the GPU") from exc
        payload, changed = scrub(response_body(result))
        if changed:  # last line of defense; the value itself is never logged
            log.warning("canary_scrubbed", extra={"fields": {"request_id": result.request_id}})
        return JSONResponse(payload)

    return app


app = create_app()
