"""Pinned Hugging Face model snapshots: safetensors only, SHA-256 verified, no pickles.

Every HF model in the project is loaded from the local path this module returns, so a model is
never fetched at an unpinned revision or loaded from a pickled checkpoint (CLAUDE.md §7.4, §7.6).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from bnb.config import HFModelConfig

# Windows without Developer Mode has no symlinks; the HF cache then copies files, which is fine.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Only these file types are fetched; pickled weights are never downloaded.
ALLOW_PATTERNS = ["*.json", "*.safetensors", "spm.model", "*.txt"]
IGNORE_PATTERNS = ["*.bin", "*.pt", "*.pth", "*.pkl", "*.ckpt", "*.h5", "*.msgpack", "onnx/*"]
PICKLE_SUFFIXES = {".bin", ".pt", ".pth", ".pkl", ".ckpt"}
WEIGHTS = "model.safetensors"


class ModelIntegrityError(Exception):
    """A model snapshot is missing, unpinned, pickled or does not match its recorded hash."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_snapshot(local: Path, cfg: HFModelConfig) -> None:
    weights = local / WEIGHTS
    if not weights.is_file():
        raise ModelIntegrityError(f"{cfg.model_id}@{cfg.revision[:8]}: no {WEIGHTS}")
    pickled = sorted(p.name for p in local.rglob("*") if p.suffix in PICKLE_SUFFIXES)
    if pickled:
        raise ModelIntegrityError(f"{cfg.model_id}: pickled files present: {pickled}")
    actual = sha256_file(weights)
    if actual != cfg.safetensors_sha256:
        raise ModelIntegrityError(f"{cfg.model_id}: {WEIGHTS} sha256 {actual[:12]} != pinned")


def ensure_model(cfg: HFModelConfig, cache_dir: Path, *, allow_download: bool = True) -> Path:
    """Return the verified local snapshot for ``cfg``, downloading it if allowed and missing."""
    from huggingface_hub import snapshot_download

    kwargs = {
        "repo_id": cfg.model_id,
        "revision": cfg.revision,
        "cache_dir": cache_dir,
        "allow_patterns": ALLOW_PATTERNS,
        "ignore_patterns": IGNORE_PATTERNS,
    }
    try:
        local = Path(snapshot_download(local_files_only=True, **kwargs))
    except Exception:  # not cached yet (huggingface_hub raises several error types here)
        if not allow_download:
            raise ModelIntegrityError(f"{cfg.model_id}@{cfg.revision[:8]} is not cached") from None
        local = Path(snapshot_download(**kwargs))
    verify_snapshot(local, cfg)
    return local
