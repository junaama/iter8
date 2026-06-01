"""Detect the active harness/session and which harness CLIs are installed."""

from __future__ import annotations

import os
import shutil

from . import claude_harness, codex_harness, config
from .models import ActiveSession


def active_session(cwd: str) -> ActiveSession | None:
    """The session most likely being worked in right now for `cwd`.

    Both harnesses are probed; the one with the more recently modified session
    file wins. Returns None when neither harness has a session for this cwd.
    """
    candidates = [
        claude_harness.active_session(cwd),
        codex_harness.active_session(cwd),
    ]
    found = [c for c in candidates if c is not None]
    if not found:
        return None
    return max(found, key=lambda s: s.modified_at)


def cli_available(harness: str) -> bool:
    """True when the harness's non-interactive CLI is on PATH."""
    cmd = config.CLAUDE_CLI[0] if harness == "claude_code" else config.CODEX_CLI[0]
    return shutil.which(cmd) is not None


def harness_from_env() -> str | None:
    """Best-effort hint about the harness we're currently running inside."""
    if os.environ.get("CLAUDECODE") or os.environ.get("CLAUDE_CODE_ENTRYPOINT"):
        return "claude_code"
    if os.environ.get("CODEX_SANDBOX") or os.environ.get("CODEX_HOME"):
        return "codex"
    return None
