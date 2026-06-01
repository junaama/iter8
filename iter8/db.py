"""SQLite persistence for the aggregate session corpus.

The schema is intentionally identical to the original `iter_local.db` so an
existing database can be reused by pointing `--db` at it.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .models import SessionRow

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id              TEXT PRIMARY KEY,
    harness         TEXT NOT NULL,
    cwd             TEXT,
    git_branch      TEXT,
    model           TEXT,
    started_at      TEXT,
    ended_at        TEXT,
    wall_time_sec   INTEGER,
    turn_count      INTEGER,
    subagent_count  INTEGER DEFAULT 0,
    tokens_in       INTEGER DEFAULT 0,
    tokens_out      INTEGER DEFAULT 0,
    first_prompt    TEXT,
    all_prompts     TEXT,
    tool_calls      TEXT,
    source_file     TEXT,
    embedding       BLOB,
    embedding_model TEXT
);

CREATE INDEX IF NOT EXISTS idx_sessions_cwd ON sessions(cwd);
CREATE INDEX IF NOT EXISTS idx_sessions_harness ON sessions(harness);
CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started_at);
"""


def init_db(path: Path) -> sqlite3.Connection:
    """Open (creating parent dirs and schema as needed) the corpus database."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def upsert(conn: sqlite3.Connection, row: SessionRow) -> None:
    """Insert or replace a session. Preserves any existing embedding."""
    conn.execute(
        """
        INSERT INTO sessions (
            id, harness, cwd, git_branch, model,
            started_at, ended_at, wall_time_sec,
            turn_count, subagent_count, tokens_in, tokens_out,
            first_prompt, all_prompts, tool_calls, source_file
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            harness=excluded.harness,
            cwd=excluded.cwd,
            git_branch=excluded.git_branch,
            model=excluded.model,
            started_at=excluded.started_at,
            ended_at=excluded.ended_at,
            wall_time_sec=excluded.wall_time_sec,
            turn_count=excluded.turn_count,
            subagent_count=excluded.subagent_count,
            tokens_in=excluded.tokens_in,
            tokens_out=excluded.tokens_out,
            first_prompt=excluded.first_prompt,
            all_prompts=excluded.all_prompts,
            tool_calls=excluded.tool_calls,
            source_file=excluded.source_file
        """,
        (
            row.id,
            row.harness,
            row.cwd,
            row.git_branch,
            row.model,
            row.started_at,
            row.ended_at,
            row.wall_time_sec,
            row.turn_count,
            row.subagent_count,
            row.tokens_in,
            row.tokens_out,
            row.first_prompt,
            "\n---\n".join(row.all_prompts),
            json.dumps(dict(row.tool_calls)),
            row.source_file,
        ),
    )


def needs_embedding(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    """Return (id, first_prompt) for rows that still need an embedding."""
    return conn.execute(
        "SELECT id, first_prompt FROM sessions "
        "WHERE embedding IS NULL AND first_prompt IS NOT NULL"
    ).fetchall()


def set_embedding(
    conn: sqlite3.Connection, session_id: str, packed: bytes, model: str
) -> None:
    conn.execute(
        "UPDATE sessions SET embedding = ?, embedding_model = ? WHERE id = ?",
        (packed, model, session_id),
    )


def embedded_rows(conn: sqlite3.Connection, harness: str | None = None) -> list:
    """All rows that carry an embedding, optionally filtered by harness."""
    sql = (
        "SELECT id, harness, model, first_prompt, all_prompts, "
        "wall_time_sec, turn_count, tool_calls, cwd, git_branch, embedding "
        "FROM sessions WHERE embedding IS NOT NULL"
    )
    params: list = []
    if harness:
        sql += " AND harness = ?"
        params.append(harness)
    return conn.execute(sql, params).fetchall()


def corpus_size(conn: sqlite3.Connection) -> tuple[int, int]:
    """Return (total sessions, sessions with embeddings)."""
    total = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    embedded = conn.execute(
        "SELECT COUNT(*) FROM sessions WHERE embedding IS NOT NULL"
    ).fetchone()[0]
    return total, embedded
