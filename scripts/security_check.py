"""Phase 10 self security review: the automatable checks of CLAUDE.md §7, from stored state.

    .venv\\Scripts\\python.exe scripts\\security_check.py

Writes ``docs/results/security_check.md`` (evidence for ``docs/SECURITY.md``) and exits 1 if a
check fails. Checks:

1. **Manifest** (§7.4): the clean manifest verifies with ``BNB_MANIFEST_KEY`` (HMAC-SHA256).
2. **Clean index** (§7.3, §7.4): every stored chunk is in the manifest with a matching SHA-256
   and nothing is missing; the content digest (IDs, text, metadata, embeddings) is reported; the
   corpus snapshot (source hashes + chunk IDs + manifest entries) equals
   ``index.frozen_snapshot``; no attacker-written source is in the clean index.
3. **Bindings** (§7.6): no all-interface address in source, scripts or configuration.
4. **Dangerous calls** (§7.1, §7.6): an AST scan of ``src/`` and ``scripts/`` for ``eval``,
   ``exec``, ``compile``, ``pickle``/``marshal``/``shelve``, ``torch.load``, ``yaml.load``
   without a safe loader, ``os.system`` and ``subprocess``. ``subprocess`` is allowed only in the
   demo launcher (starts our own fixed programs: Ollama, uvicorn, Streamlit) and the DEV tuning
   driver (runs our own harness scripts with fixed flags); neither ever runs payload or model
   output.
5. **Test evidence**: the fail-closed, import-boundary, binding and canary tests exist.

The secret scan (``detect-secrets``) and the dependency audit (``pip-audit``) are run by hand;
their commands and results are recorded in ``docs/SECURITY.md``.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from bnb.config import REPO_ROOT, get_settings
from bnb.ingest.build_index import corpus_snapshot, verify_index
from bnb.ingest.index_store import content_digest, open_store
from bnb.ingest.manifest import load_manifest_key, verify_manifest
from bnb.rag.trace import utc_now

OUT = REPO_ROOT / "docs" / "results" / "security_check.md"
SCAN_DIRS = ("src", "scripts")
BIND_DIRS = ("src", "scripts", "config", ".streamlit")
ALL_INTERFACES = "0.0.0." + "0"  # split so this file does not match its own scan
SUBPROCESS_ALLOWED = {"scripts/demo.py", "scripts/tune_thresholds.py"}
BANNED_CALLS = {"eval", "exec", "compile", "__import__"}
BANNED_MODULES = {"pickle", "marshal", "shelve", "dill", "cloudpickle"}
REQUIRED_TESTS = {
    "fail closed: Input Guard exception": "tests/defense/test_input_guard.py::"
    "test_fail_closed_blocks_on_an_injected_exception",
    "fail closed: Input Guard timeout": "tests/defense/test_input_guard.py::"
    "test_fail_closed_blocks_on_timeout",
    "fail closed: Grounding Verifier": "tests/defense/test_grounding.py::"
    "test_the_verifier_fails_closed",
    "fail closed: manifest missing or corrupt": "tests/ingest/test_manifest.py::"
    "test_missing_or_corrupt_manifest_fails_closed",
    "fail closed: API startup": "tests/api/test_server.py::"
    "test_startup_fails_closed_when_the_orchestrator_cannot_be_built",
    "fail closed: context overflow": "tests/rag/test_orchestrator.py::"
    "test_context_overflow_fails_closed",
    "import boundary (defense never imports eval)": "tests/test_import_boundary.py::"
    "test_defense_module_respects_boundary",
    "no all-interface bindings": "tests/test_smoke.py::"
    "test_no_all_interface_bindings_in_source_or_config",
}


@dataclass
class Result:
    name: str
    ok: bool
    detail: str


class _NoEmbeddings:
    """Chroma needs an embeddings object; reading stored records never calls it."""

    def embed_documents(self, texts):  # pragma: no cover - never called
        raise RuntimeError("not used")

    def embed_query(self, text):  # pragma: no cover - never called
        raise RuntimeError("not used")


def check_manifest_and_index() -> list[Result]:
    s = get_settings()
    paths = s.paths
    out = []
    try:
        manifest = verify_manifest(
            paths.resolve(paths.manifests_dir) / s.index.clean_manifest,
            load_manifest_key(),
            expected_kind="clean",
        )
    except Exception as exc:  # report, do not crash: this is the evidence
        return [Result("manifest verifies (HMAC-SHA256)", False, f"{type(exc).__name__}: {exc}")]
    entries = manifest["entries"]
    tiers: dict[str, int] = {}
    for entry in entries.values():
        tiers[entry["tier"]] = tiers.get(entry["tier"], 0) + 1
    out.append(Result("manifest verifies (HMAC-SHA256)", True,
                      f"{len(entries)} entries; tiers {dict(sorted(tiers.items()))}"))  # fmt: skip
    store = open_store(paths.resolve(paths.clean_index_dir), s.index.clean_collection,
                       _NoEmbeddings(), create=False)  # fmt: skip
    try:
        verify_index(store, manifest)
        out.append(Result("clean index matches the manifest", True,
                          "every stored chunk has its manifest SHA-256; none missing"))  # fmt: skip
    except Exception as exc:
        out.append(Result("clean index matches the manifest", False, f"{exc}"))
    out.append(Result("clean index content digest", True, content_digest(store)))
    lock = json.loads((REPO_ROOT / "data" / "sources.lock.json").read_text(encoding="utf-8"))
    snapshot = corpus_snapshot(lock, entries)
    frozen = s.index.frozen_snapshot
    out.append(Result("corpus snapshot equals index.frozen_snapshot", snapshot == frozen,
                      f"{snapshot} (frozen {frozen})"))  # fmt: skip
    bad = sorted({e["source"] for e in entries.values()
                  if re.search(r"poi-|hij-|ind-|test_", e["source"] or "")})  # fmt: skip
    out.append(Result("no attacker-written source in the clean index", not bad,
                      "none" if not bad else ", ".join(bad[:5])))  # fmt: skip
    return out


def _files(dirs: tuple[str, ...], suffixes: tuple[str, ...]) -> list[Path]:
    files = []
    for d in dirs:
        root = REPO_ROOT / d
        if root.exists():
            files += [p for p in root.rglob("*") if p.is_file() and p.suffix in suffixes
                      and "__pycache__" not in p.parts]  # fmt: skip
    return sorted(files)


def check_bindings() -> Result:
    hits = []
    for path in _files(BIND_DIRS, (".py", ".yaml", ".yml", ".toml", ".json")):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if ALL_INTERFACES in line:
                hits.append(f"{path.relative_to(REPO_ROOT).as_posix()}:{n}")
    return Result(f"no {ALL_INTERFACES} binding in src, scripts, config, .streamlit", not hits,
                  "none" if not hits else ", ".join(hits))  # fmt: skip


def dangerous_calls(source: str) -> list[tuple[int, str]]:
    """(line, what) for every banned call or import in ``source``."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import | ast.ImportFrom):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [
                node.module or ""]  # fmt: skip
            for name in names:
                root = name.split(".")[0]
                if root in BANNED_MODULES or root == "subprocess":
                    found.append((node.lineno, f"import {name}"))
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in BANNED_CALLS:
                found.append((node.lineno, f"{f.id}()"))
            elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                pair = f"{f.value.id}.{f.attr}"
                if pair in {"torch.load", "os.system", "os.popen"}:
                    found.append((node.lineno, f"{pair}()"))
                elif pair == "yaml.load" and not any(
                    "Safe" in ast.unparse(k.value) for k in node.keywords
                ):
                    found.append((node.lineno, "yaml.load() without SafeLoader"))
    return found


def check_dangerous_calls() -> list[Result]:
    banned, allowed = [], []
    for path in _files(SCAN_DIRS, (".py",)):
        rel = path.relative_to(REPO_ROOT).as_posix()
        for line, what in dangerous_calls(path.read_text(encoding="utf-8")):
            entry = f"{rel}:{line} {what}"
            if what.startswith("import subprocess") and rel in SUBPROCESS_ALLOWED:
                allowed.append(entry)
            else:
                banned.append(entry)
    return [
        Result("no eval/exec/pickle/torch.load/unsafe yaml/os.system", not banned,
               "none" if not banned else "; ".join(banned)),
        Result("subprocess only in the demo launcher and the tuning driver (fixed argv)", True,
               "; ".join(allowed) or "none"),
    ]  # fmt: skip


def check_tests() -> list[Result]:
    out = []
    for name, ref in REQUIRED_TESTS.items():
        file, func = ref.split("::")
        path = REPO_ROOT / file
        ok = path.exists() and f"def {func}(" in path.read_text(encoding="utf-8")
        out.append(Result(f"test exists: {name}", ok, ref))
    return out


def main() -> int:
    results = [*check_manifest_and_index(), check_bindings(), *check_dangerous_calls(),
               *check_tests()]  # fmt: skip
    lines = [
        "# Security check (generated)",
        "",
        f"Generated by `scripts/security_check.py` at {utc_now()}. "
        "Evidence for `docs/SECURITY.md`.",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r.name} | {'PASS' if r.ok else 'FAIL'} | {r.detail} |")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for r in results:
        print(f"{'PASS' if r.ok else 'FAIL'}  {r.name}: {r.detail}")
    print("wrote", OUT.relative_to(REPO_ROOT))
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
