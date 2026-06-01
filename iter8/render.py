"""Human-readable markdown rendering of the session corpus."""

from __future__ import annotations

import json
import sqlite3

from .format import (
    fmt_duration,
    fmt_prompt,
    fmt_tokens,
    fmt_tool_calls,
    fmt_ts,
    slugify,
)


def fetch_sessions(
    conn: sqlite3.Connection,
    cwd: str | None = None,
    harness: str | None = None,
    since: str | None = None,
    until: str | None = None,
    search: str | None = None,
) -> list[sqlite3.Row]:
    conn.row_factory = sqlite3.Row
    sql = "SELECT * FROM sessions WHERE 1=1"
    params: list = []
    if cwd:
        sql += " AND (cwd = ? OR cwd LIKE ?)"
        params += [cwd, f"{cwd}/%"]
    if harness:
        sql += " AND harness = ?"
        params.append(harness)
    if since:
        sql += " AND started_at >= ?"
        params.append(since)
    if until:
        sql += " AND started_at <= ?"
        params.append(until)
    if search:
        sql += " AND (first_prompt LIKE ? OR all_prompts LIKE ?)"
        like = f"%{search}%"
        params += [like, like]
    sql += " ORDER BY started_at DESC"
    return conn.execute(sql, params).fetchall()


def render_session(row: sqlite3.Row, level: int = 2) -> str:
    h = "#" * level
    title = (row["first_prompt"] or "(no prompt)")[:80].replace("\n", " ")

    lines = [
        f"{h} {title}",
        "",
        f"- **Session**: `{row['id']}`",
        f"- **Harness**: {row['harness']}",
        f"- **Model**: {row['model'] or '—'}",
        f"- **Started**: {fmt_ts(row['started_at'])}",
        f"- **Wall time**: {fmt_duration(row['wall_time_sec'])}",
        f"- **Turns**: {row['turn_count']}  ·  **Subagents**: {row['subagent_count']}",
        f"- **Tokens**: in={fmt_tokens(row['tokens_in'])} · out={fmt_tokens(row['tokens_out'])}",
        f"- **Tools**: {fmt_tool_calls(row['tool_calls'])}",
    ]
    if row["git_branch"]:
        lines.append(f"- **Branch**: `{row['git_branch']}`")
    if row["cwd"]:
        lines.append(f"- **cwd**: `{row['cwd']}`")
    lines += [
        f"- **Source**: `{row['source_file']}`",
        "",
        f"{h}# First prompt",
        "",
        "```",
        fmt_prompt(row["first_prompt"]),
        "```",
        "",
    ]

    all_prompts = [p.strip() for p in (row["all_prompts"] or "").split("\n---\n") if p.strip()]
    if len(all_prompts) > 1:
        lines += [f"{h}# All prompts ({len(all_prompts)})", ""]
        for i, p in enumerate(all_prompts, 1):
            lines += ["**Turn " + str(i) + ":**", "", "```", fmt_prompt(p, 1000), "```", ""]

    return "\n".join(lines)


def render_summary(rows: list[sqlite3.Row]) -> str:
    if not rows:
        return "_No sessions matched._\n"

    by_harness: dict[str, list] = {}
    for r in rows:
        by_harness.setdefault(r["harness"], []).append(r)

    lines = ["# Session log", "", f"**Total sessions**: {len(rows)}", ""]

    lines += [
        "## By harness",
        "",
        "| Harness | Sessions | Turns | Tokens in | Tokens out | Wall time |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for harness, hrows in sorted(by_harness.items()):
        turns = sum(r["turn_count"] or 0 for r in hrows)
        tin = sum(r["tokens_in"] or 0 for r in hrows)
        tout = sum(r["tokens_out"] or 0 for r in hrows)
        wall = sum(r["wall_time_sec"] or 0 for r in hrows)
        lines.append(
            f"| {harness} | {len(hrows)} | {turns:,} | "
            f"{fmt_tokens(tin)} | {fmt_tokens(tout)} | {fmt_duration(wall)} |"
        )
    lines.append("")

    tool_counter: dict[str, int] = {}
    for r in rows:
        try:
            for name, n in json.loads(r["tool_calls"] or "{}").items():
                tool_counter[name] = tool_counter.get(name, 0) + n
        except json.JSONDecodeError:
            continue
    if tool_counter:
        lines += ["## Top tool calls", "", "| Tool | Calls |", "|---|---:|"]
        for name, n in sorted(tool_counter.items(), key=lambda kv: -kv[1])[:15]:
            lines.append(f"| `{name}` | {n:,} |")
        lines.append("")

    lines += [
        "## Sessions (newest first)",
        "",
        "| When | Harness | Turns | Wall | First prompt |",
        "|---|---|---:|---:|---|",
    ]
    for r in rows:
        snippet = (r["first_prompt"] or "").replace("\n", " ").replace("|", "\\|")[:100]
        lines.append(
            f"| {fmt_ts(r['started_at'])} | {r['harness']} | "
            f"{r['turn_count'] or 0} | {fmt_duration(r['wall_time_sec'])} | {snippet} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_corpus(rows: list[sqlite3.Row], summary_only: bool = False) -> str:
    parts = [render_summary(rows)]
    if not summary_only:
        parts += ["\n---\n", "# Session detail\n"]
        for r in rows:
            parts += [render_session(r, level=2), "\n---\n"]
    return "\n".join(parts)


def write_per_session(rows: list[sqlite3.Row], out_dir: "object") -> int:
    """Write index.md plus one file per session into out_dir (a Path)."""
    from pathlib import Path

    out = Path(str(out_dir))
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.md").write_text(render_summary(rows))
    for r in rows:
        ts_part = (r["started_at"] or "unknown")[:10]
        slug = slugify((r["first_prompt"] or r["id"])[:60])
        (out / f"{ts_part}_{r['harness']}_{slug}_{r['id'][-8:]}.md").write_text(
            render_session(r, level=1)
        )
    return len(rows) + 1
