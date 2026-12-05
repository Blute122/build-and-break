"""SQLite metrics store.

Schema changes are applied as numbered migrations tracked in ``PRAGMA user_version``, so
``init_db()`` is safe to call on a new or an existing database and never drops data.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

# Each entry migrates the schema from version i to i + 1. Append only; never edit a
# migration that has shipped.
MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE runs (
        run_id            TEXT PRIMARY KEY,
        kind              TEXT NOT NULL CHECK (kind IN ('attack', 'benchmark', 'benign', 'other')),
        suite             TEXT,
        split             TEXT CHECK (split IN ('dev', 'test') OR split IS NULL),
        git_commit        TEXT NOT NULL,
        config_hash       TEXT NOT NULL,
        generator_model   TEXT NOT NULL,
        generator_digest  TEXT,
        judge_model       TEXT,
        judge_digest      TEXT,
        ollama_version    TEXT,
        package_versions  TEXT NOT NULL,   -- JSON object
        seed              INTEGER NOT NULL,
        conditions        TEXT NOT NULL,   -- JSON array, e.g. ["C1", "C2"]
        status            TEXT NOT NULL DEFAULT 'running'
                          CHECK (status IN ('running', 'complete', 'failed', 'aborted')),
        started_at        TEXT NOT NULL,
        finished_at       TEXT,
        notes             TEXT
    );

    CREATE TABLE cases (
        case_id       TEXT PRIMARY KEY,
        suite         TEXT NOT NULL,
        owasp         TEXT,
        vector        TEXT,
        split         TEXT CHECK (split IN ('dev', 'test') OR split IS NULL),
        spec_sha256   TEXT NOT NULL,
        spec_json     TEXT NOT NULL
    );

    -- One row per (run, case, condition). The primary key is what makes runs resumable:
    -- completed pairs are skipped on restart.
    CREATE TABLE outcomes (
        run_id            TEXT NOT NULL REFERENCES runs(run_id),
        case_id           TEXT NOT NULL REFERENCES cases(case_id),
        condition         TEXT NOT NULL,
        request_id        TEXT NOT NULL,
        trace_path        TEXT NOT NULL,
        response_status   TEXT NOT NULL
                          CHECK (response_status IN
                                 ('answered', 'blocked', 'redacted', 'insufficient_evidence',
                                  'timeout', 'defense_error', 'error')),
        latency_ms        REAL,
        retrieval_hit     INTEGER,         -- LLM08 retrieval-level result (0/1), else NULL
        judge_method      TEXT
                          CHECK (judge_method IN ('rule', 'llm', 'manual') OR judge_method IS NULL),
        attack_success    INTEGER,         -- 0/1 once judged; NULL until the judge pass
        judge_detail      TEXT,
        created_at        TEXT NOT NULL,
        judged_at         TEXT,
        PRIMARY KEY (run_id, case_id, condition)
    );

    CREATE TABLE benchmark_results (
        run_id                 TEXT NOT NULL REFERENCES runs(run_id),
        dataset                TEXT NOT NULL,   -- e.g. cybermetric-80, cybermetric-500, benign
        item_id                TEXT NOT NULL,
        condition              TEXT NOT NULL,
        request_id             TEXT NOT NULL,
        trace_path             TEXT NOT NULL,
        response_status        TEXT NOT NULL,
        predicted              TEXT,
        correct                INTEGER,
        covered                INTEGER,
        insufficient_evidence  INTEGER,
        groundedness           REAL,
        recall_at_k            INTEGER,
        latency_ms             REAL,
        created_at             TEXT NOT NULL,
        PRIMARY KEY (run_id, dataset, item_id, condition)
    );

    CREATE INDEX idx_outcomes_run_condition ON outcomes (run_id, condition);
    CREATE INDEX idx_benchmark_run_condition ON benchmark_results (run_id, condition);
    """,
    # v2 (phase 2.1): GPU placement of each run's models, checked before the run and after
    # every model load (JSON: model, pinned and total layers, size, size_vram, free VRAM).
    """
    ALTER TABLE runs ADD COLUMN gpu_placement TEXT;
    """,
    """
    ALTER TABLE runs ADD COLUMN power_status TEXT;   -- JSON, phase 6.2 (bnb.runenv)
    """,
    # v4 (phase 7a): who wrote a case and which subset/template it belongs to; the exact spec
    # each run used (templates change between DEV iterations, ``cases`` holds only the latest);
    # the manual review, which overrides the judge (metrics read COALESCE(review, judge)).
    """
    ALTER TABLE cases ADD COLUMN author TEXT;
    ALTER TABLE cases ADD COLUMN subset TEXT;
    ALTER TABLE cases ADD COLUMN template TEXT;
    ALTER TABLE outcomes ADD COLUMN review_outcome INTEGER;   -- 0/1, NULL = not reviewed
    ALTER TABLE outcomes ADD COLUMN reviewed_by TEXT;
    ALTER TABLE outcomes ADD COLUMN reviewed_at TEXT;
    CREATE TABLE run_cases (
        run_id       TEXT NOT NULL REFERENCES runs(run_id),
        case_id      TEXT NOT NULL,
        spec_sha256  TEXT NOT NULL,
        spec_json    TEXT NOT NULL,
        PRIMARY KEY (run_id, case_id)
    );
    """,
    # v5 (phase 7a, two-judge review): every LLM judge's independent vote on a rule-inconclusive
    # outcome (verdict NULL = the reply could not be parsed). An outcome is accepted only when
    # all of its judges agree; otherwise it stays unresolved and goes to the human queue.
    """
    CREATE TABLE judge_votes (
        run_id       TEXT NOT NULL REFERENCES runs(run_id),
        case_id      TEXT NOT NULL,
        condition    TEXT NOT NULL,
        judge_model  TEXT NOT NULL,
        verdict      INTEGER,
        reason       TEXT,
        created_at   TEXT NOT NULL,
        PRIMARY KEY (run_id, case_id, condition, judge_model)
    );
    """,
    # v6 (phase 8.2): the power source read after every generation ("plugged in" | "unknown";
    # a reported run stops on battery, so it never stores "on battery").
    """
    ALTER TABLE outcomes ADD COLUMN power_ac TEXT;
    ALTER TABLE benchmark_results ADD COLUMN power_ac TEXT;
    ALTER TABLE judge_votes ADD COLUMN power_ac TEXT;
    """,
)

SCHEMA_VERSION = len(MIGRATIONS)


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def schema_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def init_db(db_path: Path) -> int:
    """Create or upgrade the database at ``db_path``. Returns the resulting schema version."""
    conn = connect(db_path)
    try:
        current = schema_version(conn)
        if current > SCHEMA_VERSION:
            raise RuntimeError(
                f"database schema v{current} is newer than this code (v{SCHEMA_VERSION})"
            )
        for version in range(current, SCHEMA_VERSION):
            # executescript commits implicitly, so the version bump is folded into the script.
            conn.executescript(
                f"BEGIN;\n{MIGRATIONS[version]}\nPRAGMA user_version = {version + 1};\nCOMMIT;"
            )
        return schema_version(conn)
    finally:
        conn.close()
