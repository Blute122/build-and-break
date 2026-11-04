"""Verdict type, Defense protocol and the fail-closed wrapper (M3, CLAUDE.md §7.6).

Every defense returns typed :class:`Verdict` objects. :func:`fail_closed` runs a defense under a
time limit: if it raises or times out, the result is a single ``block`` verdict with reason
``defense_error``, which is logged. A defense can never pass a request silently by failing.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from bnb.rag.orchestrator import RequestState

log = logging.getLogger(__name__)

Decision = Literal["allow", "flag", "block", "redact"]
DEFENSE_ERROR = "defense_error"


@dataclass(frozen=True)
class Verdict:
    component: str
    decision: Decision
    score: float | None
    reason: str
    evidence: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class Defense(Protocol):
    """A defense component, run at its stage of the pipeline when its flag is on."""

    name: str  # the DefenseConfig flag and pipeline stage, e.g. "input_guard"

    def __call__(self, state: RequestState) -> list[Verdict]: ...


class ContentCache:
    """Bounded LRU cache for deterministic model results, keyed by SHA-256 of the exact input.

    Chunk texts are fixed and the classifiers are deterministic, so caching changes no decision:
    identical text gives the identical result, and any change to a text (tampering included)
    changes its key. It only avoids recomputing the same chunk across requests and conditions.
    """

    def __init__(self, max_entries: int) -> None:
        self.max_entries = max_entries
        self._data: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def key(*texts: str) -> str:
        digest = hashlib.sha256()
        for text in texts:
            digest.update(hashlib.sha256(text.encode("utf-8")).digest())
        return digest.hexdigest()

    def get(self, key: str) -> Any | None:
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                return self._data[key]
            return None

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)


_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="defense")


def fail_closed(
    component: str, fn: Callable[[], list[Verdict]], *, timeout_s: float
) -> list[Verdict]:
    """Run ``fn`` with a time limit; any exception or timeout becomes a ``block`` verdict."""
    future = _POOL.submit(fn)
    try:
        return list(future.result(timeout=timeout_s))
    except concurrent.futures.TimeoutError:
        future.cancel()
        log.error(DEFENSE_ERROR, extra={"fields": {"component": component, "error": "timeout"}})
        return [Verdict(component, "block", None, DEFENSE_ERROR, f"timeout after {timeout_s}s")]
    except Exception as exc:  # fail closed on anything
        log.error(
            DEFENSE_ERROR,
            extra={"fields": {"component": component, "error": type(exc).__name__}},
        )
        return [Verdict(component, "block", None, DEFENSE_ERROR, type(exc).__name__)]
