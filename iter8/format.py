"""Display formatting helpers (durations, tokens, timestamps, tool summaries)."""

from __future__ import annotations

import json
import re
from datetime import datetime


def fmt_duration(seconds: int | None) -> str:
    if not seconds:
        return "—"
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60}s"
    hours, rem = divmod(seconds, 3600)
    return f"{hours}h {rem // 60}m"


def fmt_tokens(n: int | None) -> str:
    if not n:
        return "—"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def fmt_ts(ts: str | None) -> str:
    if not ts:
        return "—"
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M")
    except (ValueError, TypeError):
        return ts


def fmt_prompt(text: str | None, max_chars: int = 2000) -> str:
    if not text:
        return "_(empty)_"
    text = text.strip()
    if len(text) > max_chars:
        extra = len(text) - max_chars
        return text[:max_chars] + f"\n\n…_(truncated, {extra} more chars)_"
    return text


def fmt_tool_calls(blob: str | None) -> str:
    """Render a JSON tool_calls blob as a compact `name`×count list."""
    if not blob:
        return "—"
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        return "—"
    if not data:
        return "—"
    items = sorted(data.items(), key=lambda kv: -kv[1])
    return ", ".join(f"`{name}`×{n}" for name, n in items)


def fmt_tool_pairs(pairs: tuple[tuple[str, int], ...], limit: int = 8) -> str:
    """Render already-parsed (name, count) pairs as a plain list."""
    if not pairs:
        return "—"
    return ", ".join(f"{name}×{n}" for name, n in pairs[:limit])


def slugify(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "-", s).strip("-")
    return s[:80] or "session"
