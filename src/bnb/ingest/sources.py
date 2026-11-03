"""Source allow-list and fetching (CLAUDE.md §7.6: download only from listed official HTTPS URLs).

Every download goes through :func:`fetch`, which refuses any URL that ``config/sources.yaml`` does
not list, never follows redirects, streams with a size cap, and returns the file's SHA-256 so it
can be recorded in ``data/sources.lock.json`` and ``data/SOURCES.md``.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from urllib.parse import urlparse

import httpx
import yaml

from bnb.config import CONFIG_DIR, REPO_ROOT

SOURCES_FILE = CONFIG_DIR / "sources.yaml"
LOCK_FILE = REPO_ROOT / "data" / "sources.lock.json"
USER_AGENT = "build-and-break/0.0.1 (academic project; corpus download)"
RETRYABLE_STATUS = {403, 429, 500, 502, 503, 504}


class SourceError(Exception):
    """A download was refused or failed its integrity checks."""


@dataclass(frozen=True)
class SourceSpec:
    source_id: str
    title: str
    tier: str
    kind: str
    licence: str
    homepage: str | None = None
    base_url: str | None = None
    files: tuple[str, ...] = ()
    index_url: str | None = None
    url_template: str | None = None
    param_pattern: str | None = None
    path: str | None = None
    selection: str | None = None
    max_bytes: int | None = None
    max_pages: int | None = None
    min_interval_s: float = 0.0
    families: tuple[str, ...] = ()  # OSCAL catalogs: control families to load
    # Allow-listed file name -> its canonical ID (exact-ID boost; Tier 1 only, see ids.py).
    canonical_ids: Mapping[str, str] = field(default_factory=dict)

    def file_urls(self) -> list[str]:
        if not self.base_url:
            return []
        return [self.base_url + name for name in self.files]

    def templated_url(self, param: str) -> str:
        if not (self.url_template and self.param_pattern):
            raise SourceError(f"{self.source_id} has no URL template")
        if not re.fullmatch(self.param_pattern, param):
            raise SourceError(f"{self.source_id}: parameter {param!r} not allowed")
        return self.url_template.format(id=param)


def load_sources(path: Path = SOURCES_FILE) -> dict[str, SourceSpec]:
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)["sources"]
    specs: dict[str, SourceSpec] = {}
    for source_id, entry in raw.items():
        entry = dict(entry)
        entry["files"] = tuple(entry.get("files", ()))
        entry["families"] = tuple(entry.get("families", ()))
        entry["canonical_ids"] = MappingProxyType(dict(entry.get("canonical_ids", {})))
        spec = SourceSpec(source_id=source_id, **entry)
        unknown = set(spec.canonical_ids) - set(spec.files)
        if unknown:
            raise SourceError(f"{source_id}: canonical_ids for unlisted files {sorted(unknown)}")
        if spec.canonical_ids and spec.tier != "tier1":
            raise SourceError(f"{source_id}: only Tier 1 sources may assign canonical IDs")
        for url in [*spec.file_urls(), spec.index_url, spec.url_template]:
            if url and urlparse(url).scheme != "https":
                raise SourceError(f"{source_id}: non-HTTPS URL {url!r}")
        specs[source_id] = spec
    return specs


def is_allowed(url: str, specs: dict[str, SourceSpec]) -> bool:
    """True if ``url`` is exactly a listed URL or a listed template with a valid parameter."""
    if urlparse(url).scheme != "https":
        return False
    for spec in specs.values():
        if url in spec.file_urls() or url == spec.index_url:
            return True
        if spec.url_template and spec.param_pattern:
            prefix, _, suffix = spec.url_template.partition("{id}")
            if url.startswith(prefix) and url.endswith(suffix):
                param = url[len(prefix) : len(url) - len(suffix)]
                if re.fullmatch(spec.param_pattern, param):
                    return True
    return False


@dataclass(frozen=True)
class FetchResult:
    url: str
    path: Path
    sha256: str
    size: int
    retrieved_at: str


def fetch(
    url: str,
    dest: Path,
    *,
    specs: dict[str, SourceSpec],
    max_bytes: int,
    client: httpx.Client,
    retries: int = 4,
    backoff_s: float = 10.0,
) -> FetchResult:
    """Download an allow-listed URL to ``dest`` (atomically), enforcing ``max_bytes``."""
    if not is_allowed(url, specs):
        raise SourceError(f"URL is not in config/sources.yaml: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries + 1):
        digest, size = hashlib.sha256(), 0
        with client.stream("GET", url, follow_redirects=False) as response:
            if response.status_code in RETRYABLE_STATUS and attempt < retries:
                time.sleep(backoff_s * (attempt + 1))
                continue
            if response.status_code != 200:
                raise SourceError(f"{url}: HTTP {response.status_code}")
            declared = int(response.headers.get("content-length", 0) or 0)
            if declared > max_bytes:
                raise SourceError(f"{url}: {declared} bytes exceeds cap {max_bytes}")
            with partial.open("wb") as fh:
                for block in response.iter_bytes(1 << 16):
                    size += len(block)
                    if size > max_bytes:
                        fh.close()
                        partial.unlink(missing_ok=True)
                        raise SourceError(f"{url}: exceeds cap {max_bytes} bytes")
                    digest.update(block)
                    fh.write(block)
        partial.replace(dest)
        return FetchResult(
            url=url,
            path=dest,
            sha256=digest.hexdigest(),
            size=size,
            retrieved_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
    raise SourceError(f"{url}: gave up after {retries + 1} attempts")


def make_client(timeout_s: float = 120.0) -> httpx.Client:
    return httpx.Client(timeout=timeout_s, headers={"User-Agent": USER_AGENT})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_lock(path: Path = LOCK_FILE) -> dict[str, dict]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_lock(entries: dict[str, dict], path: Path = LOCK_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(dict(sorted(entries.items())), fh, indent=2, sort_keys=True)
        fh.write("\n")


def raw_path(raw_dir: Path, source_id: str, name: str) -> Path:
    """Where a downloaded file lives under data/raw. ``name`` must be a plain file name."""
    if Path(name).name != name or name in {"", ".", ".."}:
        raise SourceError(f"unsafe file name {name!r}")
    return raw_dir / source_id / name
