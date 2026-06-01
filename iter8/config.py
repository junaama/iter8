"""Central configuration: paths, model names, and CLI invocations.

Everything tunable lives here so the rest of the package never hardcodes a
path, model id, or shell command. Environment variables override the defaults.
"""

from __future__ import annotations

import os
from pathlib import Path

HOME = Path.home()

# ── Harness session stores ──────────────────────────────────────────────────
CLAUDE_PROJECTS = HOME / ".claude" / "projects"
CODEX_SESSIONS = HOME / ".codex" / "sessions"
CODEX_STATE_DB = HOME / ".codex" / "state_5.sqlite"

# ── iter8's own aggregate corpus (all repos, all harnesses) ─────────────────
DEFAULT_DB = Path(
    os.environ.get("ITER8_DB", str(HOME / ".iter8" / "sessions.db"))
)

# ── Embeddings (OpenAI) ─────────────────────────────────────────────────────
EMBED_MODEL = os.environ.get("ITER8_EMBED_MODEL", "text-embedding-3-small")
EMBED_BATCH = 100
EMBED_CHAR_CAP = 8000  # rough token-ish cap per prompt before embedding

# ── Rewriter routing ────────────────────────────────────────────────────────
# Local harness CLIs, driven in non-interactive ("print") mode. The prompt is
# delivered on stdin for Claude and as a positional arg for Codex.
CLAUDE_CLI = ("claude", "-p")
CODEX_CLI = ("codex", "exec")
HARNESS_CLI_TIMEOUT_SEC = int(os.environ.get("ITER8_CLI_TIMEOUT", "240"))

# API fallbacks (used only when no harness CLI is available).
OPENAI_CHAT_MODEL = os.environ.get("ITER8_OPENAI_MODEL", "gpt-4o-mini")
ANTHROPIC_MODEL = os.environ.get("ITER8_ANTHROPIC_MODEL", "claude-3-5-haiku-latest")

# Retrieval / evidence shaping.
DEFAULT_K = 5
EVIDENCE_PROMPT_CAP = 800  # chars of each neighbor prompt shown as evidence
ACTIVE_RECENT_PROMPTS = 3  # how many recent turns of the active session to show
