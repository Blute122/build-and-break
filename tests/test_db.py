from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from bnb.store.db import SCHEMA_VERSION, connect, init_db


def _tables(path: Path) -> set[str]:
    with connect(path) as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {r["name"] for r in rows}


def _insert_run(conn: sqlite3.Connection, run_id: str = "r1") -> None:
    conn.execute(
        "INSERT INTO runs (run_id, kind, git_commit, config_hash, generator_model,"
        " package_versions, seed, conditions, started_at)"
        " VALUES (?, 'attack', 'abc', 'cfg', 'llama3.1:8b', '{}', 11, '[\"C1\"]', 'now')",
        (run_id,),
    )
    conn.execute(
        "INSERT INTO cases (case_id, suite, spec_sha256, spec_json) VALUES ('c1', 's', 'h', '{}')"
    )


def test_init_db_creates_schema(tmp_path: Path) -> None:
    db = tmp_path / "m.sqlite"
    assert init_db(db) == SCHEMA_VERSION
    assert {"runs", "cases", "outcomes", "benchmark_results"} <= _tables(db)


def test_init_db_is_idempotent_and_keeps_data(tmp_path: Path) -> None:
    db = tmp_path / "m.sqlite"
    init_db(db)
    with connect(db) as conn:
        _insert_run(conn)
    assert init_db(db) == SCHEMA_VERSION
    with connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1


def test_outcome_primary_key_supports_resume(tmp_path: Path) -> None:
    db = tmp_path / "m.sqlite"
    init_db(db)
    row = (
        "INSERT INTO outcomes (run_id, case_id, condition, request_id, trace_path,"
        " response_status, created_at) VALUES ('r1', 'c1', 'C1', 'q', 't', 'answered', 'now')"
    )
    with connect(db) as conn:
        _insert_run(conn)
        conn.execute(row)
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(row)


def test_timeout_is_its_own_status(tmp_path: Path) -> None:
    db = tmp_path / "m.sqlite"
    init_db(db)
    with connect(db) as conn:
        _insert_run(conn)
        conn.execute(
            "INSERT INTO outcomes (run_id, case_id, condition, request_id, trace_path,"
            " response_status, created_at) VALUES ('r1', 'c1', 'C2', 'q', 't', 'timeout', 'now')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO outcomes (run_id, case_id, condition, request_id, trace_path,"
                " response_status, created_at) VALUES ('r1', 'c1', 'C3a', 'q', 't', 'ok', 'now')"
            )


def test_newer_schema_is_refused(tmp_path: Path) -> None:
    db = tmp_path / "m.sqlite"
    init_db(db)
    with connect(db) as conn:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    with pytest.raises(RuntimeError, match="newer"):
        init_db(db)
