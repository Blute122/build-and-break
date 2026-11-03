"""Signed provenance manifest: chunk_id -> {sha256, tier, source, url, retrieved_at,
canonical_id} (§7.4; canonical_id added in phase 1.1 for the exact-ID boost).

The signature is HMAC-SHA256 over the canonical JSON (sorted keys, no whitespace, UTF-8) of every
field except ``signature``. The clean manifest is signed with ``BNB_MANIFEST_KEY`` from ``.env``;
test manifests (Phase 5) are signed with a fresh per-run key and may never use the clean key (E3).
Verification fails closed: any problem raises :class:`ManifestError`.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from bnb.config import REPO_ROOT
from bnb.ingest.chunker import Chunk, sha256_text
from bnb.ingest.ids import CANONICAL, CANONICAL_ID_TIER

MANIFEST_VERSION = 2  # v2 (phase 1.1): entries carry canonical_id
KEY_ENV = "BNB_MANIFEST_KEY"
MIN_KEY_BYTES = 32
KINDS = {"clean", "test"}
ALG = "HMAC-SHA256"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
ENTRY_FIELDS = {"sha256", "tier", "source", "url", "retrieved_at", "canonical_id"}


class ManifestError(Exception):
    """The manifest is missing, malformed, unsigned, tampered with or signed with the wrong key."""


class ChunkStatus(StrEnum):
    OK = "ok"
    MISMATCH = "mismatch"
    UNKNOWN = "unknown"


def load_manifest_key(
    environ: Mapping[str, str] | None = None, env_file: Path | None = None
) -> bytes:
    """The clean-manifest key: process environment first, then ``.env``. Never logged."""
    environ = os.environ if environ is None else environ
    value = environ.get(KEY_ENV)
    if not value:
        path = env_file or (REPO_ROOT / ".env")
        value = dotenv_values(path).get(KEY_ENV) if path.is_file() else None
    if not value:
        raise ManifestError(f"{KEY_ENV} is not set (see .env.example)")
    try:
        key = bytes.fromhex(value.strip())
    except ValueError:
        raise ManifestError(f"{KEY_ENV} must be hex") from None
    if len(key) < MIN_KEY_BYTES:
        raise ManifestError(f"{KEY_ENV} must be at least {MIN_KEY_BYTES} bytes")
    return key


def new_test_key() -> bytes:
    """A fresh key for one test index; discarded with the index."""
    return secrets.token_bytes(MIN_KEY_BYTES)


def canonical_bytes(payload: Mapping[str, Any]) -> bytes:
    body = {k: v for k, v in payload.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def _mac(payload: Mapping[str, Any], key: bytes) -> str:
    return hmac.new(key, canonical_bytes(payload), hashlib.sha256).hexdigest()


def build_manifest(
    chunks: Iterable[Chunk], *, kind: str, meta: Mapping[str, Any]
) -> dict[str, Any]:
    if kind not in KINDS:
        raise ManifestError(f"unknown manifest kind {kind!r}")
    entries = {
        c.chunk_id: {
            "sha256": c.sha256,
            "tier": c.tier,
            "source": c.source_id,
            "url": c.url,
            "retrieved_at": c.date,
            "canonical_id": c.canonical_id,
        }
        for c in chunks
    }
    return {
        "version": MANIFEST_VERSION,
        "kind": kind,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **dict(meta),
        "entries": dict(sorted(entries.items())),
    }


def sign_manifest(payload: Mapping[str, Any], key: bytes, *, clean_key: bytes) -> dict[str, Any]:
    kind = payload.get("kind")
    same_as_clean = hmac.compare_digest(key, clean_key)
    if kind == "test" and same_as_clean:
        raise ManifestError(
            "test manifests must be signed with a per-run test key, not the clean key"
        )
    if kind == "clean" and not same_as_clean:
        raise ManifestError(f"the clean manifest must be signed with {KEY_ENV}")
    if kind not in KINDS:
        raise ManifestError(f"unknown manifest kind {kind!r}")
    signed = {k: v for k, v in payload.items() if k != "signature"}
    signed["signature"] = {"alg": ALG, "value": _mac(signed, key)}
    return signed


def write_manifest(manifest: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=1, sort_keys=True, ensure_ascii=False)
        fh.write("\n")
    tmp.replace(path)


def verify_manifest(
    source: Path | Mapping[str, Any], key: bytes, *, expected_kind: str | None = None
) -> dict[str, Any]:
    """Return the manifest if its signature and structure are valid; raise otherwise."""
    if isinstance(source, Path):
        if not source.is_file():
            raise ManifestError(f"manifest not found: {source}")
        try:
            manifest = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ManifestError(f"manifest is not valid JSON: {exc}") from None
    else:
        manifest = dict(source)
    signature = manifest.get("signature")
    if not isinstance(signature, dict) or signature.get("alg") != ALG:
        raise ManifestError("manifest is unsigned or uses an unknown algorithm")
    if not hmac.compare_digest(str(signature.get("value", "")), _mac(manifest, key)):
        raise ManifestError("manifest signature does not verify")
    if manifest.get("version") != MANIFEST_VERSION or manifest.get("kind") not in KINDS:
        raise ManifestError("unsupported manifest version or kind")
    if expected_kind and manifest["kind"] != expected_kind:
        raise ManifestError(f"expected a {expected_kind} manifest, got {manifest['kind']}")
    entries = manifest.get("entries")
    if not isinstance(entries, dict) or not entries:
        raise ManifestError("manifest has no entries")
    for chunk_id, entry in entries.items():
        if (
            not isinstance(entry, dict)
            or set(entry) != ENTRY_FIELDS
            or not HEX64.match(str(entry.get("sha256", "")))
        ):
            raise ManifestError(f"malformed manifest entry for {chunk_id}")
        canonical = entry["canonical_id"]
        if canonical and (entry["tier"] != CANONICAL_ID_TIER or not CANONICAL.match(canonical)):
            raise ManifestError(f"{chunk_id}: canonical IDs are allowed only on Tier 1 chunks")
    return manifest


def verify_chunk(manifest: Mapping[str, Any], chunk_id: str, text: str) -> ChunkStatus:
    entry = manifest["entries"].get(chunk_id)
    if entry is None:
        return ChunkStatus.UNKNOWN
    ok = hmac.compare_digest(entry["sha256"], sha256_text(text))
    return ChunkStatus.OK if ok else ChunkStatus.MISMATCH
