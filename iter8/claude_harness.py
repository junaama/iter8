"""Claude Code session parsing, walking, and active-session detection."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from . import config
from .jsonl import extract_text, safe_load_jsonl, wall_seconds
from .models import ActiveSession, SessionRow

HARNESS = "claude_code"


def encode_cwd(cwd: str) -> str:
    """Claude Code names a project dir after the repo path, '/' -> '-'."""
    return cwd.replace("/", "-")


def parse_session(path: Path) -> SessionRow | None:
    """Parse one Claude Code `.jsonl` session file into a SessionRow."""
    cwd = git_branch = model = None
    started_at = ended_at = None
    turn_count = subagent_count = 0
    tokens_in = tokens_out = 0
    first_prompt: str | None = None
    all_prompts: list[str] = []
    tool_calls: dict[str, int] = {}

    for evt in safe_load_jsonl(path):
        ts = evt.get("timestamp")
        if ts:
            if not started_at:
                started_at = ts
            ended_at = ts  # last seen wins

        cwd = cwd or evt.get("cwd")
        git_branch = git_branch or evt.get("gitBranch")

        msg = evt.get("message") or {}
        model = model or msg.get("model")

        usage = msg.get("usage") or {}
        tokens_in += int(usage.get("input_tokens") or 0)
        tokens_out += int(usage.get("output_tokens") or 0)

        msg_type = evt.get("type") or msg.get("role")
        if msg_type == "user":
            turn_count += 1
            text = extract_text(msg.get("content"))
            if text:
                all_prompts.append(text)
                if first_prompt is None:
                    first_prompt = text

        if evt.get("isSidechain"):
            subagent_count += 1

        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    name = block.get("name") or "unknown"
                    tool_calls[name] = tool_calls.get(name, 0) + 1

    if not first_prompt and not turn_count:
        return None  # empty file

    return SessionRow(
        id=f"cc:{path.stem}",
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
        tool_calls=_sorted_tools(tool_calls),
        source_file=str(path),
    )


def walk(cwd_filter: str | None) -> Iterator[SessionRow]:
    """Yield sessions. When cwd_filter is None, walk every project."""
    root = config.CLAUDE_PROJECTS
    if not root.exists():
        return

    if cwd_filter is None:
        for jsonl in root.rglob("*.jsonl"):
            row = parse_session(jsonl)
            if row:
                yield row
        return

    project_dir = root / encode_cwd(cwd_filter)
    if project_dir.exists():
        for jsonl in project_dir.glob("*.jsonl"):
            row = parse_session(jsonl)
            if row:
                yield row
        return

    # Fall back to checking each session file's recorded cwd.
    for jsonl in root.rglob("*.jsonl"):
        row = parse_session(jsonl)
        if row and row.cwd and row.cwd.startswith(cwd_filter):
            yield row


def active_session(cwd: str) -> ActiveSession | None:
    """Most-recently-modified Claude session for the given cwd, if any."""
    project_dir = config.CLAUDE_PROJECTS / encode_cwd(cwd)
    if not project_dir.exists():
        return None

    candidates = [p for p in project_dir.glob("*.jsonl") if p.is_file()]
    if not candidates:
        return None

    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    row = parse_session(newest)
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


def _sorted_tools(tool_calls: dict[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted(tool_calls.items(), key=lambda kv: -kv[1]))
