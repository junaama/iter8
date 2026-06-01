"""The prompt improver.

Given a draft prompt, retrieve semantically similar past sessions, package them
as evidence, and ask a model to rewrite the draft into a stronger prompt. The
model is auto-routed: the active harness's local CLI (Claude/Codex in
non-interactive mode) is preferred; an API key is the fallback; a deterministic
template is the last resort when nothing else is available.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess

from . import config, detect, embeddings, retrieve
from .format import fmt_duration, fmt_tool_pairs
from .models import ActiveSession, Neighbor, RewriteResult

# Routes that drive a real model.
LLM_ROUTES = ("claude", "codex", "openai", "anthropic")


class RewriteError(RuntimeError):
    """Raised when a requested route cannot run."""


# ── Evidence + meta-prompt construction ─────────────────────────────────────

def build_evidence(neighbors: tuple[Neighbor, ...]) -> str:
    """Format nearest-neighbour sessions as grounding evidence."""
    if not neighbors:
        return "(no similar past sessions found)"

    blocks: list[str] = []
    for i, n in enumerate(neighbors, 1):
        outcome = f"{fmt_duration(n.wall_time_sec)}, {n.turn_count} turns"
        tools = fmt_tool_pairs(n.tool_calls)
        prompt = (n.first_prompt or "").strip()[: config.EVIDENCE_PROMPT_CAP]
        prompt = prompt.replace("\n", " ")
        lines = [
            f"[{i}] similarity={n.sim:.2f} · {n.harness} · {n.model or '?'}",
            f"    outcome: {outcome}",
            f"    tools used: {tools}",
        ]
        if n.cwd:
            lines.append(f"    repo: {n.cwd}")
        lines.append(f"    prompt: {prompt}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_active_context(active: ActiveSession | None) -> str:
    if not active or not active.recent_prompts:
        return "(none detected)"
    recent = "\n".join(
        f"  - {p.strip()[:200]}" for p in active.recent_prompts if p.strip()
    )
    return f"harness={active.harness}, cwd={active.cwd or '?'}\n{recent}"


META_PROMPT_TEMPLATE = """\
You are an expert prompt engineer for autonomous coding agents (Claude Code, Codex).
Rewrite the user's DRAFT prompt into a single improved prompt that will get a
better, faster, and more correct result from a coding agent.

Ground your rewrite in EVIDENCE drawn from the user's own past agent sessions
that are semantically similar to this task. Use the evidence to:
  - Add the concrete context, constraints, and acceptance criteria that similar
    sessions relied on.
  - Name the specific files, tools, or commands those sessions used, when relevant.
  - Steer away from phrasings/approaches that correlated with long, high-turn,
    or thrashing sessions.
Preserve the user's intent. Do NOT invent facts unsupported by the draft or the
evidence. Return ONLY the improved prompt as plain text — no preamble, no
commentary, no surrounding quotes or code fences.

== ACTIVE SESSION CONTEXT (what the user appears to be working on now) ==
{active}

== EVIDENCE: similar past sessions (most similar first) ==
{evidence}

== DRAFT PROMPT ==
{draft}

== IMPROVED PROMPT ==
"""


def build_meta_prompt(
    draft: str, neighbors: tuple[Neighbor, ...], active: ActiveSession | None
) -> str:
    return META_PROMPT_TEMPLATE.format(
        active=build_active_context(active),
        evidence=build_evidence(neighbors),
        draft=draft.strip(),
    )


# ── Route execution ─────────────────────────────────────────────────────────

def _run_claude_cli(meta_prompt: str) -> str:
    proc = subprocess.run(
        list(config.CLAUDE_CLI),
        input=meta_prompt,
        capture_output=True,
        text=True,
        timeout=config.HARNESS_CLI_TIMEOUT_SEC,
    )
    if proc.returncode != 0:
        raise RewriteError(f"`claude -p` failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def _run_codex_cli(meta_prompt: str) -> str:
    proc = subprocess.run(
        [*config.CODEX_CLI, meta_prompt],
        capture_output=True,
        text=True,
        timeout=config.HARNESS_CLI_TIMEOUT_SEC,
    )
    if proc.returncode != 0:
        raise RewriteError(f"`codex exec` failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def _run_openai(meta_prompt: str) -> str:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RewriteError("OPENAI_API_KEY is not set for the openai route.")
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RewriteError("`openai` package not installed.") from e
    client = OpenAI()
    resp = client.chat.completions.create(
        model=config.OPENAI_CHAT_MODEL,
        messages=[{"role": "user", "content": meta_prompt}],
        temperature=0.3,
    )
    return (resp.choices[0].message.content or "").strip()


def _run_anthropic(meta_prompt: str) -> str:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RewriteError("ANTHROPIC_API_KEY is not set for the anthropic route.")
    try:
        import anthropic
    except ImportError as e:
        raise RewriteError("`anthropic` package not installed.") from e
    client = anthropic.Anthropic()
    resp = client.messages.create(
        model=config.ANTHROPIC_MODEL,
        max_tokens=2048,
        messages=[{"role": "user", "content": meta_prompt}],
    )
    parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
    return "\n".join(parts).strip()


def offline_rewrite(draft: str, neighbors: tuple[Neighbor, ...]) -> str:
    """Deterministic, no-model fallback.

    This does not call any LLM. It augments the draft with a checklist derived
    from the tools and outcomes of similar past sessions, so the user still gets
    something grounded in real evidence when no model is reachable.
    """
    tool_counts: dict[str, int] = {}
    for n in neighbors:
        for name, count in n.tool_calls:
            tool_counts[name] = tool_counts.get(name, 0) + count
    top_tools = [
        name for name, _ in sorted(tool_counts.items(), key=lambda kv: -kv[1])[:6]
    ]

    lines = [draft.strip(), "", "Context from similar past sessions:"]
    if top_tools:
        lines.append(f"- Likely tools/areas: {', '.join(top_tools)}.")
    for i, n in enumerate(neighbors[:3], 1):
        snippet = (n.first_prompt or "").strip().replace("\n", " ")[:160]
        lines.append(
            f"- Prior task #{i} ({fmt_duration(n.wall_time_sec)}, "
            f"{n.turn_count} turns): {snippet}"
        )
    lines += [
        "",
        "Please: state assumptions explicitly, reference the relevant files,",
        "write a failing test or reproduction first, and report the passing result.",
    ]
    return "\n".join(lines)


def _execute_route(route: str, meta_prompt: str) -> str:
    runners = {
        "claude": _run_claude_cli,
        "codex": _run_codex_cli,
        "openai": _run_openai,
        "anthropic": _run_anthropic,
    }
    return runners[route](meta_prompt)


def resolve_route(active: ActiveSession | None) -> str:
    """Auto-routing policy.

    1. Prefer the active harness's local CLI when it is installed.
    2. Otherwise use whichever harness CLI is installed.
    3. Otherwise fall back to an API key (OpenAI, then Anthropic).
    4. Otherwise 'offline'.
    """
    preferred = active.harness if active else detect.harness_from_env()

    # Probe order, using canonical harness ids; map to the route name at the end.
    order = (
        ["codex", "claude_code"]
        if preferred == "codex"
        else ["claude_code", "codex"]
    )
    route_for = {"claude_code": "claude", "codex": "codex"}
    for harness in order:
        if detect.cli_available(harness):
            return route_for[harness]

    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "offline"


# ── Public entry point ──────────────────────────────────────────────────────

def improve(
    conn: sqlite3.Connection,
    draft: str,
    k: int = config.DEFAULT_K,
    cwd: str | None = None,
    route: str = "auto",
) -> RewriteResult:
    """Improve `draft` using evidence from the aggregate session corpus."""
    if not draft or not draft.strip():
        raise RewriteError("Draft prompt is empty.")

    active = detect.active_session(cwd) if cwd else None
    query_vec = embeddings.embed_query(draft)
    neighbors = tuple(retrieve.nearest(conn, query_vec, k=k))
    meta_prompt = build_meta_prompt(draft, neighbors, active)

    chosen = resolve_route(active) if route == "auto" else route

    if chosen == "offline":
        improved = offline_rewrite(draft, neighbors)
    else:
        improved = _execute_route(chosen, meta_prompt)
        if not improved:
            raise RewriteError(f"Route '{chosen}' returned an empty rewrite.")

    return RewriteResult(
        improved_prompt=improved,
        route=chosen,
        neighbors=neighbors,
        active=active,
    )
