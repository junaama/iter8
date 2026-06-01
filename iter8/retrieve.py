"""k-NN retrieval over the embedded session corpus."""

from __future__ import annotations

import json
import sqlite3

from . import config, db
from .embeddings import cosine, unpack
from .models import Neighbor


def _tool_pairs(blob: str | None) -> tuple[tuple[str, int], ...]:
    if not blob:
        return ()
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        return ()
    return tuple(sorted(data.items(), key=lambda kv: -kv[1]))


def nearest(
    conn: sqlite3.Connection,
    query_vec: list[float],
    k: int = config.DEFAULT_K,
    harness: str | None = None,
) -> list[Neighbor]:
    """Return the top-k most similar sessions to `query_vec`."""
    rows = db.embedded_rows(conn, harness=harness)

    scored: list[Neighbor] = []
    for r in rows:
        (
            sess_id,
            harness_v,
            model,
            first_prompt,
            all_prompts,
            wall,
            turns,
            tool_blob,
            cwd,
            git_branch,
            blob,
        ) = r
        sim = cosine(query_vec, unpack(blob))
        scored.append(
            Neighbor(
                sim=sim,
                id=sess_id,
                harness=harness_v,
                model=model,
                first_prompt=first_prompt,
                all_prompts=all_prompts,
                wall_time_sec=wall,
                turn_count=turns or 0,
                tool_calls=_tool_pairs(tool_blob),
                cwd=cwd,
                git_branch=git_branch,
            )
        )

    scored.sort(key=lambda n: n.sim, reverse=True)
    return scored[:k]
