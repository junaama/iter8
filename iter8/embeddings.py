"""OpenAI embeddings + vector math.

The OpenAI client is imported lazily so the rest of the package (parsing,
retrieval math, formatting) works without the dependency installed.
"""

from __future__ import annotations

import math
import os
import struct
import sqlite3
import sys

from . import config, db


class EmbeddingError(RuntimeError):
    """Raised when embeddings cannot be produced (missing key/package)."""


def pack(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


def unpack(blob: bytes) -> list[float]:
    return list(struct.unpack(f"{len(blob) // 4}f", blob))


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


def _client():
    if not os.environ.get("OPENAI_API_KEY"):
        raise EmbeddingError(
            "OPENAI_API_KEY is not set. Export it before embedding or querying."
        )
    try:
        from openai import OpenAI
    except ImportError as e:  # pragma: no cover - environment dependent
        raise EmbeddingError(
            "The `openai` package is required. Install with `pip install openai`."
        ) from e
    return OpenAI()


def embed_texts(texts: list[str], model: str = config.EMBED_MODEL) -> list[list[float]]:
    """Embed a list of texts in one API call."""
    client = _client()
    capped = [t[: config.EMBED_CHAR_CAP] for t in texts]
    resp = client.embeddings.create(model=model, input=capped)
    return [d.embedding for d in resp.data]


def embed_query(text: str, model: str = config.EMBED_MODEL) -> list[float]:
    return embed_texts([text], model=model)[0]


def embed_corpus(conn: sqlite3.Connection, model: str = config.EMBED_MODEL) -> int:
    """Embed every row missing an embedding. Returns the count embedded."""
    rows = db.needs_embedding(conn)
    if not rows:
        return 0

    print(f"Embedding {len(rows)} sessions with {model}…")
    embedded = 0
    for i in range(0, len(rows), config.EMBED_BATCH):
        batch = rows[i : i + config.EMBED_BATCH]
        vectors = embed_texts([r[1] for r in batch], model=model)
        for (sess_id, _), vec in zip(batch, vectors):
            db.set_embedding(conn, sess_id, pack(vec), model)
            embedded += 1
        conn.commit()
        print(f"  {min(i + config.EMBED_BATCH, len(rows))}/{len(rows)}",
              file=sys.stderr)
    return embedded
