"""JSONL request traces, structured JSON logging and run metadata (CLAUDE.md §7.2, §7.7).

A trace record holds the query, retrieved chunk IDs with cosine and boost, every verdict,
per-stage latency, the raw answer and the canary. Traces live under ``paths.traces_dir``
(git-ignored) and are server-side only: the canary appears there and nowhere else. Log records
carry the request ID but never the canary or the answer.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

from bnb.config import REPO_ROOT, Settings


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class TraceWriter:
    """Append-only JSONL file, one record per line; safe across threads of one process."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    @classmethod
    def for_day(cls, traces_dir: Path, prefix: str = "requests") -> TraceWriter:
        day = datetime.now(UTC).strftime("%Y%m%d")
        return cls(traces_dir / f"{prefix}-{day}.jsonl")

    def write(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, sort_keys=True, default=str)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(line + "\n")


def read_traces(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class JsonFormatter(logging.Formatter):
    """One JSON object per log line; extra fields passed as ``extra={"fields": {...}}``."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": utc_now(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_json_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger("bnb")
    root.handlers[:] = [handler]
    root.setLevel(level)
    root.propagate = False


def config_hash(settings: Settings) -> str:
    blob = json.dumps(settings.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@cache
def git_commit(repo: Path = REPO_ROOT) -> str:
    """HEAD commit read from .git files (no subprocess); "unknown" outside a checkout."""
    git = repo / ".git"
    try:
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        loose = git / ref
        if loose.is_file():
            return loose.read_text(encoding="utf-8").strip()
        for line in (git / "packed-refs").read_text(encoding="utf-8").splitlines():
            if line.endswith(" " + ref):
                return line.split(" ", 1)[0]
    except OSError:
        pass
    return "unknown"
