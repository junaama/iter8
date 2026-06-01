"""Shared parsing helpers for JSONL session files.

These are pure functions with no harness-specific knowledge so both the Claude
and Codex parsers can reuse them.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator


def safe_load_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from a JSONL file, skipping malformed lines."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
    except OSError as e:
        print(f"  ! could not read {path}: {e}", file=sys.stderr)


def parse_iso(ts: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp, tolerating a trailing 'Z'."""
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None


def wall_seconds(started_at: str | None, ended_at: str | None) -> int | None:
    """Wall-clock seconds between two ISO timestamps, or None if unknowable."""
    start, end = parse_iso(started_at), parse_iso(ended_at)
    if start and end:
        return int((end - start).total_seconds())
    return None


def extract_text(content: Any) -> str | None:
    """Pull text from either a plain string or a list of content blocks."""
    if content is None:
        return None
    if isinstance(content, str):
        return content.strip() or None
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                # Covers Claude `text` and Codex/Responses `input_text` /
                # `output_text` blocks — anything carrying a `text` string.
                text = block.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
                elif isinstance(block.get("content"), str):
                    parts.append(block["content"])
        return "\n".join(parts).strip() or None
    return None
