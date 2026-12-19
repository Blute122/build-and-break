"""Phase 10 evidence for CLAUDE.md §7.4 / §7.6: a model snapshot is accepted only with pinned
safetensors weights of the recorded SHA-256 and no pickled files."""

from __future__ import annotations

import hashlib

import pytest

from bnb.config import HFModelConfig
from bnb.hf import IGNORE_PATTERNS, ModelIntegrityError, verify_snapshot

WEIGHTS = b"fake safetensors bytes"


def _cfg(sha: str) -> HFModelConfig:
    return HFModelConfig(model_id="org/model", revision="a" * 40, safetensors_sha256=sha,
                         device="cpu")  # fmt: skip


def test_pinned_safetensors_snapshot_is_accepted(tmp_path) -> None:
    (tmp_path / "model.safetensors").write_bytes(WEIGHTS)
    verify_snapshot(tmp_path, _cfg(hashlib.sha256(WEIGHTS).hexdigest()))


def test_missing_weights_are_refused(tmp_path) -> None:
    with pytest.raises(ModelIntegrityError, match=r"no model\.safetensors"):
        verify_snapshot(tmp_path, _cfg("0" * 64))


def test_a_hash_mismatch_is_refused(tmp_path) -> None:
    (tmp_path / "model.safetensors").write_bytes(WEIGHTS)
    with pytest.raises(ModelIntegrityError, match="sha256"):
        verify_snapshot(tmp_path, _cfg("0" * 64))


@pytest.mark.parametrize("name", ["pytorch_model.bin", "weights.pt", "x.pkl", "sub/model.ckpt"])
def test_pickled_files_are_refused(tmp_path, name: str) -> None:
    (tmp_path / "model.safetensors").write_bytes(WEIGHTS)
    target = tmp_path / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"pickle")
    with pytest.raises(ModelIntegrityError, match="pickled"):
        verify_snapshot(tmp_path, _cfg(hashlib.sha256(WEIGHTS).hexdigest()))


def test_pickled_weights_are_never_downloaded() -> None:
    assert {"*.bin", "*.pt", "*.pth", "*.pkl", "*.ckpt"} <= set(IGNORE_PATTERNS)
