"""iter8 — aggregate your coding-agent sessions and forge better prompts.

iter8 walks every Claude Code and Codex session across every repo into a single
SQLite corpus, embeds the prompts, and uses nearest-neighbour evidence to
rewrite a draft prompt into a stronger one.
"""

from __future__ import annotations

__version__ = "0.1.0"
