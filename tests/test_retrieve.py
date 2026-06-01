from pathlib import Path

from iter8 import db, retrieve
from iter8.embeddings import cosine, pack, unpack
from iter8.models import SessionRow


def _row(sess_id, prompt):
    return SessionRow(
        id=sess_id, harness="claude_code", cwd="/r", git_branch=None,
        model="m", started_at=None, ended_at=None, wall_time_sec=10,
        turn_count=1, subagent_count=0, tokens_in=0, tokens_out=0,
        first_prompt=prompt, all_prompts=(prompt,),
        tool_calls=(("Read", 2),), source_file="f",
    )


def test_pack_unpack_roundtrip():
    vec = [0.1, -0.5, 3.25]
    assert unpack(pack(vec)) == [0.1, -0.5, 3.25] or \
        all(abs(a - b) < 1e-6 for a, b in zip(unpack(pack(vec)), vec))


def test_cosine():
    assert cosine([1, 0], [1, 0]) == 1.0
    assert cosine([1, 0], [0, 1]) == 0.0
    assert cosine([0, 0], [1, 1]) == 0.0


def test_nearest_orders_by_similarity():
    conn = db.init_db(Path(":memory:"))
    db.upsert(conn, _row("cc:a", "alpha"))
    db.upsert(conn, _row("cc:b", "beta"))
    conn.commit()
    # 'a' aligned with query, 'b' orthogonal
    db.set_embedding(conn, "cc:a", pack([1.0, 0.0]), "test")
    db.set_embedding(conn, "cc:b", pack([0.0, 1.0]), "test")

    out = retrieve.nearest(conn, [1.0, 0.0], k=5)
    assert [n.id for n in out] == ["cc:a", "cc:b"]
    assert out[0].sim > out[1].sim
    assert out[0].tool_calls == (("Read", 2),)


def test_nearest_harness_filter():
    conn = db.init_db(Path(":memory:"))
    db.upsert(conn, _row("cc:a", "alpha"))
    conn.commit()
    db.set_embedding(conn, "cc:a", pack([1.0, 0.0]), "test")
    assert retrieve.nearest(conn, [1.0, 0.0], harness="codex") == []
    assert len(retrieve.nearest(conn, [1.0, 0.0], harness="claude_code")) == 1
