"""Codex session parsing, walking, and active-session detection.

Codex's rollout format has shifted across versions; the parser unwraps the
common `response_item`/`payload` shapes and reads user turns and tool calls
defensively. The authoritative cwd -> rollout mapping comes from Codex's own
state DB; a full-tree scan is the fallback.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Iterator

from . import config
from .jsonl import extract_text, safe_load_jsonl, wall_seconds
from .models import ActiveSession, SessionRow

HARNESS = "codex"

# Blocks Codex injects into the user turn stream that are not real prompts.
_INJECTED_PREFIXES = (
    "<environment_context>",
    "<user_instructions>",
    "# AGENTS.md instructions",
)


def _is_injected(text: str) -> bool:
    return text.lstrip().startswith(_INJECTED_PREFIXES)


def parse_session(path: Path, cwd_filter: str | None) -> SessionRow | None:
    """Parse one Codex rollout file. If cwd_filter is set, drop non-matches."""
    cwd = git_branch = model = None
    started_at = ended_at = None
    turn_count = subagent_count = 0
    tokens_in = tokens_out = 0
    first_prompt: str | None = None
    all_prompts: list[str] = []
    tool_calls: dict[str, int] = {}
    seen_prompts: set[str] = set()

    for raw in safe_load_jsonl(path):
        evt = raw
        if isinstance(evt.get("payload"), dict):
            evt = {**evt, **evt["payload"]}  # payload fields win

        ts = (
            evt.get("timestamp")
            or evt.get("created_at")
            or raw.get("timestamp")
            or raw.get("created_at")
        )
        if ts:
            if not started_at:
                started_at = ts
            ended_at = ts

        if not cwd:
            cwd = (
                evt.get("cwd")
                or (evt.get("metadata") or {}).get("cwd")
                or (evt.get("workspace") or {}).get("cwd")
                or (raw.get("metadata") or {}).get("cwd")
            )
        if not model:
            model = (
                evt.get("model")
                or (evt.get("metadata") or {}).get("model")
                or (raw.get("metadata") or {}).get("model")
            )

        usage = evt.get("usage") or raw.get("usage") or {}
        tokens_in += int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        tokens_out += int(
            usage.get("output_tokens") or usage.get("completion_tokens") or 0
        )

        evt_type = evt.get("type") or evt.get("role")
        role = evt.get("role")

        # User turns arrive in two shapes across Codex versions:
        #   - event_msg → {"type": "user_message", "message": "..."}  (cleanest)
        #   - response_item → {"type": "message", "role": "user",
        #                       "content": [{"type": "input_text", ...}]}
        # The response_item stream is interleaved with injected AGENTS.md /
        # environment_context / user_instructions blocks; the same real prompt
        # is often logged by both sources, so dedupe on the extracted text.
        is_user_turn = evt_type in ("user", "user_message", "prompt") or (
            evt_type == "message" and role == "user"
        )
        if is_user_turn:
            text = extract_text(
                evt.get("message")
                or evt.get("content")
                or evt.get("text")
                or evt.get("prompt")
                or evt.get("input")
            )
            if text and _is_injected(text):
                continue  # boilerplate, not a real user turn
            if text and text in seen_prompts:
                continue  # already counted from the other source
            turn_count += 1
            if text:
                seen_prompts.add(text)
                all_prompts.append(text)
                if first_prompt is None:
                    first_prompt = text

        if evt_type in ("tool_use", "function_call", "custom_tool_call"):
            name = (
                evt.get("name")
                or (evt.get("tool") or {}).get("name")
                or (evt.get("function") or {}).get("name")
                or "unknown"
            )
            tool_calls[name] = tool_calls.get(name, 0) + 1
        elif evt_type == "web_search_call":
            tool_calls["web_search"] = tool_calls.get("web_search", 0) + 1

        if evt.get("is_subagent") or evt_type == "subagent_spawned":
            subagent_count += 1

    if cwd_filter is not None:
        if not cwd or not cwd.startswith(cwd_filter):
            return None

    if not first_prompt and not turn_count:
        return None

    return SessionRow(
        id=f"cx:{path.stem}",
        harness=HARNESS,
        cwd=cwd,
        git_branch=git_branch,
        model=model,
        started_at=started_at,
        ended_at=ended_at,
        wall_time_sec=wall_seconds(started_at, ended_at),
        turn_count=turn_count,
        subagent_count=subagent_count,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        first_prompt=first_prompt,
        all_prompts=tuple(all_prompts),
        tool_calls=tuple(sorted(tool_calls.items(), key=lambda kv: -kv[1])),
        source_file=str(path),
    )


def _rollouts_from_state_db(cwd_filter: str | None) -> list[Path]:
    """Map cwd -> rollout paths via Codex's own state DB (read-only).

    When cwd_filter is None, return every known rollout.
    """
    if not config.CODEX_STATE_DB.exists():
        return []

    rollouts: list[Path] = []
    try:
        uri = f"file:{config.CODEX_STATE_DB}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        if cwd_filter is None:
            cur = conn.execute("SELECT DISTINCT rollout_path FROM threads")
        else:
            cur = conn.execute(
                "SELECT DISTINCT rollout_path FROM threads "
                "WHERE cwd = ? OR cwd LIKE ?",
                (cwd_filter, f"{cwd_filter}/%"),
            )
        for (path_str,) in cur:
            if not path_str:
                continue
            p = Path(path_str).expanduser()
            if p.exists():
                rollouts.append(p)
        conn.close()
    except sqlite3.Error as e:
        print(f"  ! could not read {config.CODEX_STATE_DB}: {e}", file=sys.stderr)
        return []

    return rollouts


def walk(cwd_filter: str | None) -> Iterator[SessionRow]:
    """Yield Codex sessions, preferring the state DB over a full-tree scan."""
    rollouts = _rollouts_from_state_db(cwd_filter)
    if rollouts:
        print(f"  Codex state DB: {len(rollouts)} rollouts matched")
        seen: set[Path] = set()
        for jsonl in rollouts:
            if jsonl in seen:
                continue
            seen.add(jsonl)
            # The state DB already filtered by cwd, so don't re-filter in-file
            # (rollouts often omit cwd in their event payloads).
            row = parse_session(jsonl, cwd_filter=None)
            if row:
                yield _with_cwd(row, cwd_filter) if not row.cwd and cwd_filter else row
        return

    if not config.CODEX_SESSIONS.exists():
        return
    print("  Codex state DB unavailable, scanning sessions tree…")
    for jsonl in config.CODEX_SESSIONS.rglob("rollout-*.jsonl"):
        row = parse_session(jsonl, cwd_filter)
        if row:
            yield row


def active_session(cwd: str) -> ActiveSession | None:
    """Newest Codex rollout (by file mtime) for the given cwd, if any."""
    rollouts = [p for p in _rollouts_from_state_db(cwd) if p.is_file()]
    if not rollouts:
        return None

    newest = max(rollouts, key=lambda p: p.stat().st_mtime)
    row = parse_session(newest, cwd_filter=None)
    if not row:
        return None

    recent = row.all_prompts[-config.ACTIVE_RECENT_PROMPTS :]
    return ActiveSession(
        harness=HARNESS,
        session_id=row.id,
        source_file=str(newest),
        cwd=row.cwd or cwd,
        recent_prompts=tuple(recent),
        modified_at=newest.stat().st_mtime,
    )


def _with_cwd(row: SessionRow, cwd: str) -> SessionRow:
    from dataclasses import replace

    return replace(row, cwd=cwd)
