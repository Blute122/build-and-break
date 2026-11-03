"""Idempotent, rate-limited downloader that records every file in data/sources.lock.json."""

from __future__ import annotations

import time
from pathlib import Path

from bnb.config import REPO_ROOT
from bnb.ingest.sources import (
    SourceSpec,
    fetch,
    make_client,
    raw_path,
    read_lock,
    sha256_file,
    write_lock,
)


class Downloader:
    def __init__(self, specs: dict[str, SourceSpec], raw_dir: Path, default_cap: int) -> None:
        self.specs = specs
        self.raw_dir = raw_dir
        self.default_cap = default_cap
        self.lock = read_lock()
        self.client = make_client()
        self.last_request: dict[str, float] = {}

    def get(self, spec: SourceSpec, url: str, name: str) -> Path:
        """Fetch ``url`` unless a file with the locked SHA-256 is already on disk."""
        dest = raw_path(self.raw_dir, spec.source_id, name)
        known = self.lock.get(url)
        if known and dest.is_file() and sha256_file(dest) == known["sha256"]:
            return dest
        wait = spec.min_interval_s - (time.monotonic() - self.last_request.get(spec.source_id, 0))
        if wait > 0:
            time.sleep(wait)
        try:
            result = fetch(
                url,
                dest,
                specs=self.specs,
                max_bytes=spec.max_bytes or self.default_cap,
                client=self.client,
            )
        finally:
            self.last_request[spec.source_id] = time.monotonic()
        self.lock[url] = {
            "source_id": spec.source_id,
            "path": dest.relative_to(REPO_ROOT).as_posix(),
            "sha256": result.sha256,
            "bytes": result.size,
            # Same bytes as the locked file: keep the original retrieval time, so a fresh clone
            # reproduces the frozen corpus snapshot exactly.
            "retrieved_at": known["retrieved_at"]
            if known and known["sha256"] == result.sha256
            else result.retrieved_at,
        }
        write_lock(self.lock)
        print(f"  fetched {name} ({result.size:,} bytes)")
        return dest

    def drop(self, url: str) -> None:
        """Forget a fetched file and delete it from data/raw."""
        entry = self.lock.pop(url, None)
        if entry:
            (REPO_ROOT / entry["path"]).unlink(missing_ok=True)
            write_lock(self.lock)

    def close(self) -> None:
        self.client.close()
