"""Orchestrate extraction of sessions into the aggregate corpus.

Unlike the original single-repo script, the default here is to aggregate
*every* session across *every* repo. Pass a cwd to scope the scan.
"""

from __future__ import annotations

import sqlite3

from . import claude_harness, codex_harness, db
from .embeddings import EmbeddingError, embed_corpus


def extract(conn: sqlite3.Connection, cwd: str | None) -> tuple[int, int]:
    """Walk both harnesses into the corpus. Returns (claude_count, codex_count)."""
    scope = cwd or "ALL repos"
    print(f"Scanning Claude Code sessions ({scope})…")
    cc = 0
    for row in claude_harness.walk(cwd):
        db.upsert(conn, row)
        cc += 1
    conn.commit()
    print(f"  → {cc} Claude Code sessions")

    print(f"Scanning Codex sessions ({scope})…")
    cx = 0
    for row in codex_harness.walk(cwd):
        db.upsert(conn, row)
        cx += 1
    conn.commit()
    print(f"  → {cx} Codex sessions")
    return cc, cx


def extract_and_embed(
    conn: sqlite3.Connection, cwd: str | None, do_embed: bool
) -> None:
    extract(conn, cwd)
    total, embedded = db.corpus_size(conn)
    print(f"\nCorpus: {total} sessions, {embedded} embedded.")
    if do_embed:
        try:
            n = embed_corpus(conn)
            print(f"Embedded {n} new sessions.")
        except EmbeddingError as e:
            print(f"  ! embedding skipped: {e}")
