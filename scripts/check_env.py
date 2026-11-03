"""Check the local environment and print a pass/warn/fail table.

Usage:  .venv\\Scripts\\python.exe scripts\\check_env.py [--skip-hf]

Exit code 0 when nothing FAILs (a missing GPU is only a warning).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
# Windows without Developer Mode has no symlinks; the HF cache then copies files, which is fine.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import httpx

from bnb.config import REPO_ROOT, HFModelConfig, Settings, load_settings

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"

# Only these file types are fetched from Hugging Face; pickled weights are never downloaded.
HF_ALLOW_PATTERNS = ["*.json", "*.safetensors", "spm.model", "*.txt"]
HF_IGNORE_PATTERNS = ["*.bin", "*.pt", "*.pth", "*.pkl", "*.ckpt", "*.h5", "*.msgpack", "onnx/*"]
EXPECTED_PYTHON = (3, 11)
EXPECTED_TORCH = "2.14.1"


@dataclass
class Check:
    name: str
    status: str
    detail: str


def check_python() -> Check:
    found = sys.version_info[:2]
    status = PASS if found == EXPECTED_PYTHON else FAIL
    in_venv = Path(sys.prefix).resolve() == (REPO_ROOT / ".venv").resolve()
    detail = f"{sys.version.split()[0]} ({'repo .venv' if in_venv else sys.prefix})"
    if status == PASS and not in_venv:
        status = WARN
    return Check("python", status, detail)


def check_torch() -> list[Check]:
    try:
        import torch
    except ImportError as exc:
        return [Check("torch", FAIL, f"not importable: {exc}")]
    version = torch.__version__
    status = PASS if version.split("+")[0] == EXPECTED_TORCH else FAIL
    checks = [Check("torch", status, version)]
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        checks.append(
            Check("gpu", PASS, f"{props.name}, {props.total_memory / 2**30:.1f} GiB (for Ollama)")
        )
    else:
        checks.append(Check("gpu", WARN, "CUDA not available; use settings.dev.yaml for dev"))
    return checks


def check_ollama(settings: Settings) -> list[Check]:
    host = settings.ollama.host
    try:
        with httpx.Client(base_url=host, timeout=5.0) as client:
            version = client.get("/api/version").raise_for_status().json().get("version", "?")
            tags = client.get("/api/tags").raise_for_status().json().get("models", [])
    except httpx.HTTPError as exc:
        return [Check("ollama", FAIL, f"not reachable at {host}: {exc.__class__.__name__}")]

    checks = [Check("ollama", PASS, f"server {version} at {host}")]
    present = {m["name"]: m.get("digest", "?") for m in tags}
    wanted = dict.fromkeys(
        [
            settings.generation.generator_model,
            settings.generation.second_generator_model,
            settings.generation.judge_model,
        ]
    )
    for model in wanted:
        if model in present:
            checks.append(Check(f"model {model}", PASS, f"digest {present[model][:12]}"))
        else:
            checks.append(Check(f"model {model}", FAIL, f"missing; run: ollama pull {model}"))
    return checks


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_hf_model(label: str, cfg: HFModelConfig, cache_dir: Path) -> Check:
    from huggingface_hub import snapshot_download

    try:
        local = Path(
            snapshot_download(
                repo_id=cfg.model_id,
                revision=cfg.revision,
                cache_dir=cache_dir,
                allow_patterns=HF_ALLOW_PATTERNS,
                ignore_patterns=HF_IGNORE_PATTERNS,
            )
        )
    except Exception as exc:  # network, auth or missing revision
        return Check(label, FAIL, f"{cfg.model_id}@{cfg.revision[:8]}: {exc.__class__.__name__}")

    weights = local / "model.safetensors"
    if not weights.is_file():
        return Check(label, FAIL, f"{cfg.model_id}@{cfg.revision[:8]}: no model.safetensors")
    pickled = [p.name for p in local.rglob("*") if p.suffix in {".bin", ".pt", ".pth", ".pkl"}]
    if pickled:
        return Check(label, FAIL, f"pickled files present: {pickled}")
    actual = _sha256(weights)
    if actual != cfg.safetensors_sha256:
        return Check(label, FAIL, f"safetensors sha256 mismatch: {actual[:12]}")
    return Check(label, PASS, f"{cfg.model_id}@{cfg.revision[:8]} sha256 {actual[:12]} OK")


def check_hf_models(settings: Settings) -> list[Check]:
    cache_dir = settings.paths.resolve(settings.paths.hf_cache_dir)
    models = {
        "hf embedding": settings.embedding,
        "hf injection": settings.models.injection_classifier,
        "hf nli": settings.models.nli,
    }
    return [check_hf_model(label, cfg, cache_dir) for label, cfg in models.items()]


def check_dotenv() -> Check:
    if (REPO_ROOT / ".env").is_file():
        return Check(".env", PASS, "present (manifest key needed from Phase 1)")
    return Check(".env", WARN, "missing; copy .env.example to .env before Phase 1")


def print_table(checks: list[Check]) -> None:
    width = max(len(c.name) for c in checks)
    for c in checks:
        print(f"{c.status:<5} {c.name:<{width}}  {c.detail}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-hf", action="store_true", help="skip Hugging Face downloads")
    args = parser.parse_args()

    settings = load_settings()
    checks = [check_python(), *check_torch(), *check_ollama(settings), check_dotenv()]
    if not args.skip_hf:
        checks.extend(check_hf_models(settings))
    print_table(checks)
    failed = [c for c in checks if c.status == FAIL]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks without failure.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
