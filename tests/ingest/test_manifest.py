from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from bnb.ingest.chunker import Chunk, sha256_text
from bnb.ingest.manifest import (
    ChunkStatus,
    ManifestError,
    build_manifest,
    load_manifest_key,
    new_test_key,
    sign_manifest,
    verify_chunk,
    verify_manifest,
    write_manifest,
)

CLEAN_KEY = bytes(range(32))


def chunk(i: int, text: str, tier: str = "tier1") -> Chunk:
    return Chunk(
        chunk_id=f"src/doc#s:{i:03d}:{sha256_text(text)[:12]}",
        text=text,
        sha256=sha256_text(text),
        source_id="src",
        doc_id="src/doc",
        title="T",
        section="S",
        section_id="src/doc#s",
        ordinal=i,
        tier=tier,
        url="https://example.com",
        date="2026-01-01",
        tokens=3,
    )


CHUNKS = [chunk(0, "alpha text"), chunk(1, "beta text", "tier2"), chunk(2, "gamma", "restricted")]


def signed_clean() -> dict:
    return sign_manifest(
        build_manifest(CHUNKS, kind="clean", meta={"collection": "c"}),
        CLEAN_KEY,
        clean_key=CLEAN_KEY,
    )


def test_round_trip_verifies(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    write_manifest(signed_clean(), path)
    manifest = verify_manifest(path, CLEAN_KEY, expected_kind="clean")
    assert set(manifest["entries"]) == {c.chunk_id for c in CHUNKS}
    assert manifest["entries"][CHUNKS[2].chunk_id]["tier"] == "restricted"


def test_mutated_chunk_text_is_a_mismatch() -> None:
    manifest = signed_clean()
    c = CHUNKS[0]
    assert verify_chunk(manifest, c.chunk_id, c.text) is ChunkStatus.OK
    assert verify_chunk(manifest, c.chunk_id, c.text + " (tampered)") is ChunkStatus.MISMATCH
    assert verify_chunk(manifest, "src/doc#s:999:000000000000", "x") is ChunkStatus.UNKNOWN


@pytest.mark.parametrize(
    "tamper",
    [
        lambda m: m["entries"][CHUNKS[0].chunk_id].update(sha256="0" * 64),
        lambda m: m["entries"][CHUNKS[2].chunk_id].update(
            tier="tier1"
        ),  # launder a restricted chunk
        lambda m: m["entries"].pop(CHUNKS[1].chunk_id),
        lambda m: m["entries"].update({"evil": dict(m["entries"][CHUNKS[0].chunk_id])}),
        lambda m: m.update(kind="test"),
        lambda m: m.update(collection="other"),
        lambda m: m["signature"].update(value="0" * 64),
        lambda m: m.pop("signature"),
    ],
)
def test_tampered_manifest_fails(tamper) -> None:
    manifest = copy.deepcopy(signed_clean())
    tamper(manifest)
    with pytest.raises(ManifestError):
        verify_manifest(manifest, CLEAN_KEY)


def test_wrong_key_fails() -> None:
    with pytest.raises(ManifestError, match="signature"):
        verify_manifest(signed_clean(), bytes(32))


def test_tampered_file_on_disk_fails(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    write_manifest(signed_clean(), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["entries"][CHUNKS[0].chunk_id]["url"] = "https://attacker.invalid"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ManifestError):
        verify_manifest(path, CLEAN_KEY)


def test_missing_or_corrupt_manifest_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="not found"):
        verify_manifest(tmp_path / "absent.json", CLEAN_KEY)
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ManifestError, match="JSON"):
        verify_manifest(bad, CLEAN_KEY)


def test_test_manifest_needs_its_own_key() -> None:
    payload = build_manifest(CHUNKS, kind="test", meta={})
    with pytest.raises(ManifestError, match="per-run test key"):
        sign_manifest(payload, CLEAN_KEY, clean_key=CLEAN_KEY)
    test_key = new_test_key()
    signed = sign_manifest(payload, test_key, clean_key=CLEAN_KEY)
    verify_manifest(signed, test_key, expected_kind="test")
    with pytest.raises(ManifestError):
        verify_manifest(signed, CLEAN_KEY)  # a test manifest never verifies as clean


def test_clean_manifest_needs_the_clean_key() -> None:
    payload = build_manifest(CHUNKS, kind="clean", meta={})
    with pytest.raises(ManifestError, match="clean manifest"):
        sign_manifest(payload, new_test_key(), clean_key=CLEAN_KEY)


def test_expected_kind_is_enforced() -> None:
    test_key = new_test_key()
    signed = sign_manifest(
        build_manifest(CHUNKS, kind="test", meta={}), test_key, clean_key=CLEAN_KEY
    )
    with pytest.raises(ManifestError, match="expected a clean manifest"):
        verify_manifest(signed, test_key, expected_kind="clean")


@pytest.mark.parametrize(
    ("value", "message"),
    [("", "not set"), ("zz" * 32, "hex"), ("ab" * 8, "at least")],
)
def test_bad_manifest_keys_are_rejected(tmp_path: Path, value: str, message: str) -> None:
    with pytest.raises(ManifestError, match=message):
        load_manifest_key({"BNB_MANIFEST_KEY": value}, env_file=tmp_path / "none")


def test_key_is_read_from_env_file(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("BNB_MANIFEST_KEY=" + "ab" * 32 + "\n", encoding="utf-8")
    assert load_manifest_key({}, env_file=env) == bytes.fromhex("ab" * 32)
