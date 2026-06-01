# iter8

Aggregate every coding-agent session you've ever run — across **all** repos and
both **Claude Code** and **Codex** — into one searchable corpus, then use that
history to **forge a better prompt** from a rough draft.

The original prototype only returned nearest-neighbour sessions. `iter8` adds
the missing piece: it takes your draft, retrieves the most similar past
sessions, packages them as *evidence* (their phrasing, the tools they used, how
long they ran, how many turns they took), and asks a model to rewrite your
draft into a stronger prompt grounded in that evidence.

## How the rewrite is routed

`iter8 improve` auto-detects the harness you're working in and drives its local
CLI in non-interactive mode — no extra API key needed for the rewrite step:

1. **Active harness CLI** — `claude -p` (prompt via stdin) or `codex exec`,
   chosen from the detected active session for the current repo.
2. **Any installed harness CLI** — whichever of `claude` / `codex` is on `PATH`.
3. **API fallback** — `OPENAI_API_KEY` (chat) then `ANTHROPIC_API_KEY`.
4. **`offline`** — a deterministic, evidence-grounded template (no model call).

Force a specific engine with `--route {auto,claude,codex,openai,anthropic,offline}`.

## Requirements

- Python ≥ 3.10
- `OPENAI_API_KEY` in your environment — used to embed prompts for retrieval
  (`extract --embed`, `query`, `improve`). The rewrite step itself does **not**
  need a key when a harness CLI is available.
- Optional: `pip install 'iter8[anthropic]'` for the Anthropic API route.

## Install

```bash
cd ~/dev/iter8
pip install -e .          # adds the `iter8` command
# or run without installing:
python3 -m iter8 <command>
```

## Usage

```bash
# 1. Build/refresh the aggregate corpus (all repos, both harnesses).
iter8 extract --embed                 # add --cwd PATH to scope to one repo

# 2. The headline feature: rewrite a draft prompt.
iter8 improve "add rate limiting to the order placement endpoint"
iter8 improve "fix the flaky settle test" --show-evidence   # evidence to stderr
iter8 improve "..." --route claude --k 8

# 3. Raw nearest-neighbour lookup (the old behaviour).
iter8 query "migrate this table to the new design system"

# 4. Inspect what iter8 thinks you're working on.
iter8 active

# 5. Human-readable logs + corpus stats.
iter8 render --summary --out summary.md
iter8 stats
```

The improved prompt is written to **stdout** (evidence/diagnostics go to
stderr), so it pipes cleanly:

```bash
iter8 improve "scaffold the websocket gateway" | pbcopy
```

## Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `ITER8_DB` | `~/.iter8/sessions.db` | Corpus location |
| `OPENAI_API_KEY` | — | Embeddings + OpenAI rewrite route |
| `ANTHROPIC_API_KEY` | — | Anthropic rewrite route |
| `ITER8_EMBED_MODEL` | `text-embedding-3-small` | Embedding model |
| `ITER8_OPENAI_MODEL` | `gpt-4o-mini` | OpenAI rewrite model |
| `ITER8_ANTHROPIC_MODEL` | `claude-3-5-haiku-latest` | Anthropic rewrite model |
| `ITER8_CLI_TIMEOUT` | `240` | Harness CLI timeout (seconds) |

## Layout

```
iter8/
  config.py          paths, models, CLI invocations (all tunables)
  models.py          frozen dataclasses (SessionRow, Neighbor, ActiveSession, RewriteResult)
  jsonl.py           shared JSONL parsing helpers
  format.py          display formatting
  db.py              SQLite schema + upsert + queries
  claude_harness.py  Claude Code parse / walk / active-session
  codex_harness.py   Codex parse / walk / active-session (via state DB)
  detect.py          active-session + harness-CLI detection
  embeddings.py      OpenAI embeddings + vector math
  retrieve.py        k-NN over the corpus
  rewrite.py         evidence → meta-prompt → routed rewrite  (the core)
  extract.py         extraction orchestrator
  render.py          markdown rendering
  cli.py             argparse entry point
```

## Notes

- Money/None safety, immutable records, and many-small-files are intentional.
- The corpus DB can contain prompt text; it is `.gitignore`d.
- The schema matches the original `iter_local.db`, so an existing DB can be
  reused with `--db /path/to/iter_local.db`.
