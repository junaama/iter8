import json

from iter8 import claude_harness, codex_harness, config


def _write_jsonl(path, events):
    path.write_text("\n".join(json.dumps(e) for e in events))


def test_parse_claude_session(tmp_path):
    f = tmp_path / "abc123.jsonl"
    _write_jsonl(
        f,
        [
            {
                "type": "user",
                "timestamp": "2026-05-21T10:00:00Z",
                "cwd": "/repo",
                "gitBranch": "main",
                "message": {"role": "user", "content": "build the thing"},
            },
            {
                "type": "assistant",
                "timestamp": "2026-05-21T10:02:00Z",
                "message": {
                    "model": "claude-opus-4-8",
                    "usage": {"input_tokens": 100, "output_tokens": 50},
                    "content": [{"type": "tool_use", "name": "Edit"}],
                },
            },
            {"type": "user", "timestamp": "2026-05-21T10:05:00Z",
             "message": {"role": "user", "content": "now test it"}},
        ],
    )
    row = claude_harness.parse_session(f)
    assert row is not None
    assert row.id == "cc:abc123"
    assert row.harness == "claude_code"
    assert row.cwd == "/repo"
    assert row.git_branch == "main"
    assert row.model == "claude-opus-4-8"
    assert row.first_prompt == "build the thing"
    assert row.turn_count == 2
    assert row.all_prompts == ("build the thing", "now test it")
    assert row.tool_calls == (("Edit", 1),)
    assert row.tokens_in == 100 and row.tokens_out == 50
    assert row.wall_time_sec == 300


def test_parse_claude_empty_returns_none(tmp_path):
    f = tmp_path / "empty.jsonl"
    f.write_text("")
    assert claude_harness.parse_session(f) is None


def test_claude_active_session(tmp_path, monkeypatch):
    projects = tmp_path / "projects"
    cwd = "/Users/x/dev/proj"
    encoded = projects / claude_harness.encode_cwd(cwd)
    encoded.mkdir(parents=True)
    f = encoded / "sess.jsonl"
    _write_jsonl(
        f,
        [{"type": "user", "timestamp": "2026-05-21T10:00:00Z",
          "cwd": cwd, "message": {"role": "user", "content": "do work"}}],
    )
    monkeypatch.setattr(config, "CLAUDE_PROJECTS", projects)

    active = claude_harness.active_session(cwd)
    assert active is not None
    assert active.harness == "claude_code"
    assert active.session_id == "cc:sess"
    assert active.recent_prompts == ("do work",)


def test_claude_active_session_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CLAUDE_PROJECTS", tmp_path / "nope")
    assert claude_harness.active_session("/no/repo") is None


def test_parse_codex_real_shapes(tmp_path):
    """Modern Codex rollout: payload-wrapped, input_text blocks, user_message
    events, injected AGENTS.md/environment_context noise, and dup logging."""
    f = tmp_path / "rollout-real.jsonl"

    def ri_user(text):
        return {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        }

    _write_jsonl(
        f,
        [
            {"type": "session_meta", "payload": {"id": "x"}},
            ri_user("# AGENTS.md instructions for /x\n<INSTRUCTIONS>…"),  # noise
            ri_user("<environment_context><cwd>/x</cwd></environment_context>"),  # noise
            {
                "type": "event_msg",
                "timestamp": "2026-02-06T22:00:00Z",
                "payload": {"type": "user_message", "message": "create the thing\n"},
            },
            ri_user("create the thing"),  # same prompt via the other source -> dedup
            ri_user("second ask"),
            {"type": "response_item", "payload": {"type": "function_call", "name": "shell"}},
            {"type": "response_item", "payload": {"type": "web_search_call"}},
        ],
    )

    row = codex_harness.parse_session(f, cwd_filter=None)
    assert row is not None
    assert row.first_prompt == "create the thing"
    assert row.all_prompts == ("create the thing", "second ask")
    assert row.turn_count == 2  # boilerplate skipped, duplicate counted once
    tools = dict(row.tool_calls)
    assert tools == {"shell": 1, "web_search": 1}


def test_parse_codex_skips_internal_blocks(tmp_path):
    f = tmp_path / "rollout-1.jsonl"
    _write_jsonl(
        f,
        [
            {"type": "message", "role": "user", "timestamp": "2026-05-21T10:00:00Z",
             "content": "<environment_context>noise</environment_context>"},
            {"type": "message", "role": "user", "timestamp": "2026-05-21T10:01:00Z",
             "content": "real task here"},
            {"type": "function_call", "name": "shell"},
        ],
    )
    row = codex_harness.parse_session(f, cwd_filter=None)
    assert row is not None
    assert row.first_prompt == "real task here"
    assert row.turn_count == 1  # internal block skipped before counting
    assert row.tool_calls == (("shell", 1),)
