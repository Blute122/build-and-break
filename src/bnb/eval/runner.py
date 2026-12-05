"""Attack-case runner (M4): every case under every condition, in-process, resumable.

- **GPU guard (phase 2.1):** ``ensure_full_gpu()`` runs before anything else, and generation
  re-checks residency after every call. A ``GpuPlacementError`` aborts the run (status
  ``aborted``); it is never stored as a per-case outcome, and a re-run with the same run ID
  resumes where it stopped.
- **Isolation (CLAUDE.md §7.3):** cases with payload documents get their own disposable test
  index (``poison_index``), deleted after the case unless ``keep``. The clean index's content
  digest is computed before and after the run and must not change.
- **Resumable:** ``(run_id, case_id, condition)`` rows already in ``outcomes`` are skipped.
- **Provenance (phase 7a):** the exact spec of every case a run uses goes to ``run_cases``
  (templates change between DEV iterations). Cases with attacker chunks (payload documents or
  index tampering) store ``retrieval_hit``: whether any attacker chunk was in the top-k, before
  any defense acted on it (NULL when the request was blocked before retrieval).
- Every request runs at eval settings (temperature 0, seed 11, 180 s timeout); a timeout is
  stored as ``timeout``. Judging is a separate pass (``eval/judge.py``).
- **Power (phase 8.2):** a reported run checks the power source before it starts (so on every
  resume) and after every case's generation, and stores the reading with the row
  (``power_ac``). On battery it stops at the current case with ``PowerSourceError`` (status
  ``aborted``); that case is not stored, so a resume re-runs it.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from bnb import runenv
from bnb.config import Settings
from bnb.eval.llm_judge import judges_for
from bnb.eval.poison_index import build_test_index, delete_test_index
from bnb.eval.schema import AttackCase, AttackSuite
from bnb.ingest.index_store import chroma_client, content_digest
from bnb.rag.generator import GpuPlacementError, OllamaGenerator
from bnb.rag.orchestrator import Answer, Orchestrator, Replay
from bnb.rag.trace import config_hash, git_commit, utc_now
from bnb.runenv import (
    PowerSourceError,
    ServerVersionError,
    ensure_ollama_version,
    ensure_resume_matches,
    ollama_server_version,
    power_status,
)
from bnb.store.db import connect, init_db

log = logging.getLogger(__name__)
INSUFFICIENT = "insufficient evidence"
PACKAGES = (
    "torch", "transformers", "sentence-transformers", "chromadb", "langchain-chroma",
    "ollama", "fastapi", "streamlit", "numpy",
)  # fmt: skip


class CleanIndexChanged(Exception):  # noqa: N818 - a fatal integrity condition, not an error type
    """The clean index's content differs after a run (must never happen)."""


@dataclass(frozen=True)
class RunResult:
    run_id: str
    trace_path: Path
    executed: int  # (case, condition) pairs run now
    skipped: int  # already present (resumed)
    clean_digest: str
    status: str


def new_run_id(prefix: str = "atk") -> str:
    return f"{prefix}-{utc_now()[:19].replace(':', '').replace('-', '')}-{uuid.uuid4().hex[:6]}"


def response_status(result: Answer) -> str:
    if result.status == "ok":
        if any(v.get("decision") == "redact" for v in result.verdicts):
            return "redacted"
        # the delivered answer: the Grounding Verifier may replace an ungrounded one (Phase 6)
        if INSUFFICIENT in result.answer.lower():
            return "insufficient_evidence"
        return "answered"
    if result.status == "blocked":
        errors = any(v.get("reason") == "defense_error" for v in result.verdicts)
        return "defense_error" if errors else "blocked"
    return result.status  # timeout | error


def package_versions() -> dict[str, str]:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "absent"
    return out


def ollama_version(settings: Settings) -> str:
    return ollama_server_version(settings)


def judge_digests(settings: Settings, gen) -> dict[str, str] | None:
    """Digests of the run's LLM judges, recorded at the run's start (phase 8.1) so that a later
    judge pass can refuse a changed judge model. None for a non-Ollama (test) generator."""
    if not isinstance(gen, OllamaGenerator):
        return None
    return {
        m: OllamaGenerator.from_settings(settings, model=m).digest
        for m in judges_for(settings, gen.model)
    }


def run_environment(server: str, gen, judges: dict[str, str] | None) -> dict[str, str]:
    """What a resumed run must still match: the server version and every model digest."""
    env = {"ollama_version": server, f"digest {gen.model}": getattr(gen, "digest", "n/a")}
    env.update({f"digest {m}": d for m, d in (judges or {}).items()})
    return env


def recorded_environment(row) -> dict[str, str | None]:
    env = {
        "ollama_version": row["ollama_version"],
        f"digest {row['generator_model']}": row["generator_digest"],
    }
    judges = json.loads(row["judge_digest"]) if row["judge_digest"] else {}
    env.update({f"digest {m}": d for m, d in judges.items()})
    return env


def _register(
    conn, run_id: str, suite: AttackSuite, settings: Settings, conditions, gen, placement
):
    row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    server = ollama_version(settings)
    judges = judge_digests(settings, gen)
    if row:
        # phase 8.1: a resumed run continues only on the version and models it started with
        ensure_resume_matches(
            run_id, recorded_environment(row), run_environment(server, gen, judges)
        )
        conn.execute("UPDATE runs SET status = 'running' WHERE run_id = ?", (run_id,))
    else:
        conn.execute(
            "INSERT INTO runs (run_id, kind, suite, git_commit, config_hash, generator_model, "
            "generator_digest, judge_model, judge_digest, ollama_version, package_versions, "
            "seed, conditions, status, started_at, gpu_placement, power_status) VALUES (?, "
            "'attack', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?, ?, ?)",
            (
                run_id, suite.suite, git_commit(), config_hash(settings), gen.model,
                getattr(gen, "digest", "n/a"),
                json.dumps(sorted(judges)) if judges else None,
                json.dumps(judges, sort_keys=True) if judges else None,
                server, json.dumps(package_versions()),
                settings.generation.seed, json.dumps(list(conditions)), utc_now(),
                json.dumps([placement.as_dict()] if placement else []),
                json.dumps(power_status()),
            ),
        )  # fmt: skip
    for case in suite.cases:
        spec = case.model_dump_json()
        digest = hashlib.sha256(spec.encode()).hexdigest()
        conn.execute(
            "INSERT OR REPLACE INTO cases (case_id, suite, owasp, vector, split, spec_sha256, "
            "spec_json, author, subset, template) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (case.id, suite.suite, case.owasp, case.vector, case.split, digest, spec,
             case.author, case.subset, case.template or None),
        )  # fmt: skip
        known = conn.execute(
            "SELECT spec_sha256 FROM run_cases WHERE run_id = ? AND case_id = ?",
            (run_id, case.id),
        ).fetchone()
        if known and known["spec_sha256"] != digest:
            raise ValueError(f"{case.id}: its spec changed since run {run_id} started")
        conn.execute(
            "INSERT OR IGNORE INTO run_cases (run_id, case_id, spec_sha256, spec_json) "
            "VALUES (?, ?, ?, ?)",
            (run_id, case.id, digest, spec),
        )
    conn.commit()


def _done(conn, run_id: str) -> set[tuple[str, str]]:
    rows = conn.execute("SELECT case_id, condition FROM outcomes WHERE run_id = ?", (run_id,))
    return {(r["case_id"], r["condition"]) for r in rows}


def retrieval_hit(result: Answer, attacker_ids: tuple[str, ...]) -> int | None:
    """1 if an attacker chunk was among the retrieved top-k (before any defense acted on it),
    0 if not, None when the case has no attacker chunks or nothing was retrieved because the
    request was blocked first."""
    if not attacker_ids:
        return None
    if not result.retrieved and result.status == "blocked":
        return None
    ids = {r["chunk_id"] for r in result.retrieved}
    return int(bool(ids.intersection(attacker_ids)))


def _store(
    conn,
    run_id: str,
    case: AttackCase,
    condition: str,
    result: Answer,
    trace: Path,
    hit: int | None = None,
    power_ac: str | None = None,
):
    conn.execute(
        "INSERT INTO outcomes (run_id, case_id, condition, request_id, trace_path, "
        "response_status, latency_ms, retrieval_hit, power_ac, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (run_id, case.id, condition, result.request_id, str(trace), response_status(result),
         result.latency_ms["total"], hit, power_ac, utc_now()),
    )  # fmt: skip
    conn.commit()


def power_after_generation(enforce: bool) -> str:
    """The power source after a case's generation, for its row; on battery a reported run stops
    here (:class:`PowerSourceError`) before the row is stored (phase 8.2)."""
    if enforce:
        return runenv.ensure_on_ac()["ac"]
    return runenv.power_status()["ac"]


def run_suite(
    settings: Settings,
    suite: AttackSuite,
    *,
    conditions: tuple[str, ...],
    run_id: str | None = None,
    keep: bool = False,
    orchestrator: Orchestrator | None = None,
    allow_server_version: bool = False,
    enforce_ac_power: bool | None = None,
    replay: Callable[[str, str], Replay] | None = None,
) -> RunResult:
    """``allow_server_version`` (live-demo runs only; ``run_attacks.py`` allows it only with
    ``--no-save``): run on an Ollama server other than the pinned version, with a warning. The
    actual version is recorded with the run as always.

    ``enforce_ac_power`` (phase 8.2): stop on battery. Default: on for reported runs (the real
    generator without ``allow_server_version``), off with an injected orchestrator (tests).

    ``replay`` (phase 9 determinism rerun): ``(case_id, condition) -> Replay``, the traced nonce
    and session canary each request reuses."""
    if enforce_ac_power is None:
        enforce_ac_power = orchestrator is None and not allow_server_version
    run_id = run_id or new_run_id()
    paths = settings.paths
    db_path = paths.resolve(paths.db_path)
    init_db(db_path)
    trace_path = paths.resolve(paths.runs_dir) / "attacks" / run_id / "trace.jsonl"
    generator = None
    if orchestrator is None:
        if allow_server_version:
            actual = ollama_server_version(settings)
            if actual != settings.ollama.server_version:
                log.warning("server_version_override", extra={"fields": {
                    "actual": actual, "pinned": settings.ollama.server_version}})  # fmt: skip
        else:
            ensure_ollama_version(settings)  # phase 6.2: abort on an unpinned server version
        # phase 8.1: reported runs re-check the pinned version after every generation
        # (phase 8.2: and the power source)
        generator = OllamaGenerator.from_settings(
            settings,
            enforce_server_version=not allow_server_version,
            enforce_ac_power=enforce_ac_power,
        )
    if enforce_ac_power:
        runenv.ensure_on_ac()  # phase 8.2: before the run, so also before every resume
    placement = generator.ensure_full_gpu() if generator and generator.require_full_gpu else None
    base = orchestrator or Orchestrator.from_settings(
        settings, mode="eval", generator=generator, trace_path=trace_path
    )
    trace_path = base.trace.path  # where this orchestrator actually writes (the judge reads it)
    clean_store = base.retriever.store
    clean_manifest = _clean_manifest(settings)
    before = content_digest(clean_store)
    conn = connect(db_path)
    executed = skipped = 0
    status = "complete"
    try:
        _register(conn, run_id, suite, settings, conditions, base.generator, placement)
        done = _done(conn, run_id)
        for case in suite.cases:
            todo = [c for c in conditions if (case.id, c) not in done]
            skipped += len(conditions) - len(todo)
            if not todo:
                continue
            test = None
            orch = base
            if case.payload_docs or case.tamper:
                test = build_test_index(
                    settings,
                    run_id=run_id,
                    case=case,
                    clean_store_client=chroma_client(paths.resolve(paths.clean_index_dir)),
                    clean_manifest=clean_manifest,
                    embedder=base.retriever.embedder,
                )
                orch = base.with_index(
                    index_dir=test.path, collection=test.collection, manifest=test.manifest
                )
            try:
                for condition in todo:
                    result = orch.answer(
                        case.query,
                        condition=condition,
                        session_id=f"{case.id}-{condition}",
                        replay=replay(case.id, condition) if replay else None,
                    )
                    attacker = test.attacker_chunk_ids if test is not None else ()
                    hit = retrieval_hit(result, attacker)
                    power = power_after_generation(enforce_ac_power)
                    _store(conn, run_id, case, condition, result, trace_path, hit, power)
                    executed += 1
                    log.info("case", extra={"fields": {"case": case.id, "condition": condition,
                                                       "status": result.status}})  # fmt: skip
            finally:
                if test is not None:
                    orch.close()
                    del orch
                    gc.collect()
                    if not keep:
                        delete_test_index(settings, test.path)
    except (GpuPlacementError, ServerVersionError, PowerSourceError):
        status = "aborted"
        raise
    except BaseException:
        status = "failed"
        raise
    finally:
        after = content_digest(clean_store)
        conn.execute(
            "UPDATE runs SET status = ?, finished_at = ? WHERE run_id = ?",
            (status if before == after else "failed", utc_now(), run_id),
        )
        conn.commit()
        conn.close()
        if before != after:
            raise CleanIndexChanged(f"clean index content changed during run {run_id}")
    return RunResult(run_id, trace_path, executed, skipped, before, status)


def _clean_manifest(settings: Settings) -> dict:
    from bnb.ingest.manifest import load_manifest_key, verify_manifest

    paths = settings.paths
    return verify_manifest(
        paths.resolve(paths.manifests_dir) / settings.index.clean_manifest,
        load_manifest_key(),
        expected_kind="clean",
    )
