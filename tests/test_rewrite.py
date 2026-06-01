from pathlib import Path

import pytest

from iter8 import db, detect, embeddings, retrieve, rewrite
from iter8.models import Neighbor


def _neighbor(sim=0.5, prompt="migrate the order book"):
    return Neighbor(
        sim=sim, id="cc:x", harness="claude_code", model="claude-opus-4-8",
        first_prompt=prompt, all_prompts=prompt, wall_time_sec=600,
        turn_count=12, tool_calls=(("Edit", 9), ("Bash", 4)),
        cwd="/repo", git_branch="main",
    )


def test_build_evidence_includes_prompt_and_outcome():
    ev = rewrite.build_evidence((_neighbor(),))
    assert "migrate the order book" in ev
    assert "similarity=0.50" in ev
    assert "Edit×9" in ev
    assert "12 turns" in ev


def test_build_evidence_empty():
    assert rewrite.build_evidence(()) == "(no similar past sessions found)"


def test_build_meta_prompt_contains_sections():
    mp = rewrite.build_meta_prompt("do X", (_neighbor(),), None)
    assert "do X" in mp
    assert "IMPROVED PROMPT" in mp
    assert "migrate the order book" in mp
    assert "(none detected)" in mp  # no active session


def test_offline_rewrite_is_grounded():
    out = rewrite.offline_rewrite("fix the bug", (_neighbor(),))
    assert "fix the bug" in out
    assert "Edit" in out  # top tool surfaced from evidence
    assert "failing test" in out


def test_resolve_route_offline_when_nothing_available(monkeypatch):
    monkeypatch.setattr(detect, "cli_available", lambda h: False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert rewrite.resolve_route(None) == "offline"


def test_resolve_route_prefers_api_over_offline(monkeypatch):
    monkeypatch.setattr(detect, "cli_available", lambda h: False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert rewrite.resolve_route(None) == "openai"


def test_resolve_route_prefers_claude_cli(monkeypatch):
    monkeypatch.setattr(detect, "cli_available", lambda h: h == "claude_code")
    assert rewrite.resolve_route(None) == "claude"


def test_improve_offline_end_to_end(monkeypatch):
    conn = db.init_db(Path(":memory:"))  # empty corpus -> no neighbors
    monkeypatch.setattr(embeddings, "embed_query", lambda text: [1.0, 0.0])
    result = rewrite.improve(conn, "ship the feature", route="offline")
    assert result.route == "offline"
    assert "ship the feature" in result.improved_prompt
    assert result.neighbors == ()


def test_improve_empty_draft_raises(monkeypatch):
    conn = db.init_db(Path(":memory:"))
    monkeypatch.setattr(embeddings, "embed_query", lambda text: [1.0, 0.0])
    with pytest.raises(rewrite.RewriteError):
        rewrite.improve(conn, "   ", route="offline")
