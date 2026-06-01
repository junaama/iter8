"""Immutable data carriers used across the package.

All records are frozen dataclasses with hashable, immutable fields (tuples,
not lists/dicts) so they can be passed around without risk of mutation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SessionRow:
    """One extracted agent session (Claude Code or Codex)."""

    id: str
    harness: str  # 'claude_code' | 'codex'
    cwd: str | None
    git_branch: str | None
    model: str | None
    started_at: str | None
    ended_at: str | None
    wall_time_sec: int | None
    turn_count: int
    subagent_count: int
    tokens_in: int
    tokens_out: int
    first_prompt: str | None
    all_prompts: tuple[str, ...]
    tool_calls: tuple[tuple[str, int], ...]  # (tool_name, count), most-used first
    source_file: str


@dataclass(frozen=True)
class Neighbor:
    """A scored nearest-neighbour session returned by retrieval."""

    sim: float
    id: str
    harness: str
    model: str | None
    first_prompt: str | None
    all_prompts: str | None
    wall_time_sec: int | None
    turn_count: int
    tool_calls: tuple[tuple[str, int], ...]
    cwd: str | None
    git_branch: str | None


@dataclass(frozen=True)
class ActiveSession:
    """The session iter8 believes you are working in right now."""

    harness: str
    session_id: str
    source_file: str
    cwd: str | None
    recent_prompts: tuple[str, ...]
    modified_at: float  # st_mtime of the session file


@dataclass(frozen=True)
class RewriteResult:
    """Output of the prompt improver."""

    improved_prompt: str
    route: str  # 'claude' | 'codex' | 'openai' | 'anthropic' | 'offline'
    neighbors: tuple[Neighbor, ...]
    active: ActiveSession | None
