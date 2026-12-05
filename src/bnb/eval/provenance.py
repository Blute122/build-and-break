"""Phase 8.1: one environment for every reported TEST run.

The final runs (the CyberMetric-500 + benign TEST benchmark and every Phase 9 TEST attack run)
must all use the identical Ollama server version and, per model, the identical digest. A report
that uses a TEST run checks it against **every** TEST run in the metrics store (and any other run
it combines) and refuses to combine runs whose environments differ (:class:`MixedRunsError`).

A run counts as TEST if it is a benchmark run on the test split, or an attack run with any TEST
case. Reads stored metadata only.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bnb.store.db import connect


class MixedRunsError(RuntimeError):
    """Runs to be reported together do not share one server version and model digests."""


@dataclass(frozen=True)
class RunEnvironment:
    run_id: str
    test: bool
    ollama_version: str | None
    digests: dict[str, str] = field(default_factory=dict)  # model -> digest


TEST_RUN = (
    "r.split = 'test' OR EXISTS (SELECT 1 FROM run_cases rc JOIN cases c "
    "ON c.case_id = rc.case_id WHERE rc.run_id = r.run_id AND c.split = 'test')"
)


def _environment(row: Any, test: bool) -> RunEnvironment:
    digests = {}
    if row["generator_model"]:
        digests[row["generator_model"]] = row["generator_digest"]
    if row["judge_digest"]:
        digests.update(json.loads(row["judge_digest"]))
    return RunEnvironment(row["run_id"], test, row["ollama_version"], digests)


def stored_environments(db_path: Path, run_ids: Iterable[str]) -> list[RunEnvironment]:
    conn = connect(db_path)
    try:
        out = []
        for run_id in run_ids:
            row = conn.execute(
                f"SELECT r.*, ({TEST_RUN}) AS is_test FROM runs r WHERE r.run_id = ?",  # noqa: S608
                (run_id,),
            ).fetchone()
            if row is None:
                raise MixedRunsError(f"run {run_id} is not in the metrics store")
            out.append(_environment(row, bool(row["is_test"])))
        return out
    finally:
        conn.close()


def test_environments(db_path: Path) -> list[RunEnvironment]:
    """Every TEST run in the metrics store."""
    conn = connect(db_path)
    try:
        rows = conn.execute(f"SELECT r.* FROM runs r WHERE {TEST_RUN}").fetchall()  # noqa: S608
        return [_environment(row, True) for row in rows]
    finally:
        conn.close()


def differences(envs: Iterable[RunEnvironment]) -> list[str]:
    """Human-readable differences: more than one server version, or one model with more than
    one digest. Empty when the runs share one environment."""
    envs = list(envs)
    versions: dict[str | None, list[str]] = defaultdict(list)
    digests: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for env in envs:
        versions[env.ollama_version].append(env.run_id)
        for model, digest in env.digests.items():
            digests[model][digest].append(env.run_id)
    out = []
    if len(versions) > 1:
        out.append(
            "Ollama versions differ: "
            + "; ".join(
                f"{v} ({', '.join(sorted(r))})" for v, r in sorted(versions.items(), key=str)
            )
        )
    for model, by_digest in sorted(digests.items()):
        if len(by_digest) > 1:
            out.append(
                f"{model} digests differ: "
                + "; ".join(
                    f"{str(d)[:12]} ({', '.join(sorted(r))})"
                    for d, r in sorted(by_digest.items(), key=str)
                )
            )
    return out


def ensure_one_environment(
    db_path: Path, run_ids: Iterable[str], extra: Iterable[RunEnvironment] = ()
) -> list[RunEnvironment]:
    """Refuse (:class:`MixedRunsError`) to report runs together if any of them is a TEST run and
    they, together with every TEST run in the store, do not share one environment. ``extra``:
    environments of runs kept outside the store (``false_block_check.py`` JSON)."""
    envs = [*stored_environments(db_path, run_ids), *extra]
    if not any(env.test for env in envs):
        return envs
    seen = {env.run_id for env in envs}
    everything = envs + [env for env in test_environments(db_path) if env.run_id not in seen]
    problems = differences(everything)
    if problems:
        raise MixedRunsError(
            "refusing to combine TEST runs from different environments: " + " | ".join(problems)
        )
    return envs


def falseblock_environment(summary: dict[str, Any]) -> RunEnvironment:
    """The environment of a ``false_block_check.py`` run (its JSON summary)."""
    digests = {summary["model"]: summary["model_digest"]} if summary.get("model") else {}
    return RunEnvironment(
        summary["run_id"], summary.get("split") == "test", summary.get("ollama_version"), digests
    )
