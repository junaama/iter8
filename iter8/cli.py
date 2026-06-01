"""iter8 command-line interface.

Subcommands:
    extract   Scan harness sessions into the aggregate corpus (+ optional embed)
    query     Show the nearest past sessions for a prompt (raw k-NN)
    improve   Rewrite a draft prompt using aggregate session evidence
    active    Show the auto-detected active session for the current repo
    render    Emit human-readable markdown of the corpus
    stats     Print corpus counts
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import config, db, embeddings, extract as extract_mod, render as render_mod
from . import retrieve, rewrite
from .detect import active_session
from .format import fmt_duration


def _open(args: argparse.Namespace):
    return db.init_db(Path(args.db))


def cmd_extract(args: argparse.Namespace) -> int:
    conn = _open(args)
    extract_mod.extract_and_embed(conn, args.cwd, do_embed=args.embed)
    print(f"\nDB at {Path(args.db).resolve()}")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    conn = _open(args)
    try:
        qvec = embeddings.embed_query(args.prompt)
    except embeddings.EmbeddingError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    neighbors = retrieve.nearest(conn, qvec, k=args.k, harness=args.harness)
    if not neighbors:
        print("No embedded sessions yet. Run `iter8 extract --embed` first.")
        return 0
    print(f"\nTop {len(neighbors)} nearest neighbors for: {args.prompt!r}\n")
    for n in neighbors:
        snippet = (n.first_prompt or "")[:140].replace("\n", " ")
        print(
            f"  sim={n.sim:.3f}  {n.harness:11}  {n.model or '?':20}  "
            f"{fmt_duration(n.wall_time_sec)}  {n.turn_count}t"
        )
        print(f"    {snippet}…\n")
    return 0


def cmd_improve(args: argparse.Namespace) -> int:
    conn = _open(args)
    cwd = args.cwd or os.getcwd()
    try:
        result = rewrite.improve(conn, args.prompt, k=args.k, cwd=cwd, route=args.route)
    except embeddings.EmbeddingError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except rewrite.RewriteError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.show_evidence:
        print(f"# route: {result.route}", file=sys.stderr)
        if result.active:
            print(
                f"# active: {result.active.harness} {result.active.session_id}",
                file=sys.stderr,
            )
        print("# evidence:", file=sys.stderr)
        print(rewrite.build_evidence(result.neighbors), file=sys.stderr)
        print("# ---", file=sys.stderr)

    # Improved prompt goes to stdout so it can be piped or copied cleanly.
    print(result.improved_prompt)
    return 0


def cmd_active(args: argparse.Namespace) -> int:
    cwd = args.cwd or os.getcwd()
    active = active_session(cwd)
    if not active:
        print(f"No active session detected for {cwd}")
        return 0
    print(f"Active session for {cwd}:")
    print(f"  harness : {active.harness}")
    print(f"  session : {active.session_id}")
    print(f"  source  : {active.source_file}")
    if active.recent_prompts:
        print("  recent prompts:")
        for p in active.recent_prompts:
            print(f"    - {p.strip()[:120]}")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    if not Path(args.db).exists():
        print(f"DB not found at {args.db}. Run `iter8 extract` first.", file=sys.stderr)
        return 1
    conn = db.init_db(Path(args.db))
    rows = render_mod.fetch_sessions(
        conn, args.cwd, args.harness, args.since, args.until, args.search
    )
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        print("No sessions matched the filters.", file=sys.stderr)
        return 0

    if args.out_dir:
        n = render_mod.write_per_session(rows, args.out_dir)
        print(f"Wrote {n} files to {Path(args.out_dir).resolve()}/")
        return 0

    output = render_mod.render_corpus(rows, summary_only=args.summary)
    if args.out:
        Path(args.out).write_text(output)
        print(f"Wrote {args.out} ({len(rows)} sessions)")
    else:
        sys.stdout.write(output)
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    if not Path(args.db).exists():
        print(f"DB not found at {args.db}. Run `iter8 extract` first.", file=sys.stderr)
        return 1
    conn = db.init_db(Path(args.db))
    total, embedded = db.corpus_size(conn)
    print(f"Corpus: {total} sessions, {embedded} embedded  ({args.db})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="iter8", description=__doc__)
    p.add_argument("--db", default=str(config.DEFAULT_DB), help="Corpus DB path")
    sub = p.add_subparsers(dest="command", required=True)

    pe = sub.add_parser("extract", help="Scan harness sessions into the corpus")
    pe.add_argument("--cwd", help="Scope to one repo (default: ALL repos)")
    pe.add_argument("--embed", action="store_true", help="Compute embeddings (OpenAI)")
    pe.set_defaults(func=cmd_extract)

    pq = sub.add_parser("query", help="Show nearest past sessions (raw k-NN)")
    pq.add_argument("prompt")
    pq.add_argument("--k", type=int, default=config.DEFAULT_K)
    pq.add_argument("--harness", choices=["claude_code", "codex"])
    pq.set_defaults(func=cmd_query)

    pi = sub.add_parser("improve", help="Rewrite a draft prompt using evidence")
    pi.add_argument("prompt")
    pi.add_argument("--k", type=int, default=config.DEFAULT_K)
    pi.add_argument("--cwd", help="Repo for active-session detection (default: cwd)")
    pi.add_argument(
        "--route",
        default="auto",
        choices=["auto", "claude", "codex", "openai", "anthropic", "offline"],
        help="Force a rewrite engine (default: auto-route)",
    )
    pi.add_argument(
        "--show-evidence",
        action="store_true",
        help="Print route + retrieved evidence to stderr",
    )
    pi.set_defaults(func=cmd_improve)

    pa = sub.add_parser("active", help="Show the detected active session")
    pa.add_argument("--cwd", help="Repo to inspect (default: cwd)")
    pa.set_defaults(func=cmd_active)

    pr = sub.add_parser("render", help="Emit human-readable markdown")
    pr.add_argument("--cwd")
    pr.add_argument("--harness", choices=["claude_code", "codex"])
    pr.add_argument("--since")
    pr.add_argument("--until")
    pr.add_argument("--search")
    pr.add_argument("--summary", action="store_true")
    pr.add_argument("--out")
    pr.add_argument("--out-dir")
    pr.add_argument("--limit", type=int)
    pr.set_defaults(func=cmd_render)

    ps = sub.add_parser("stats", help="Print corpus counts")
    ps.set_defaults(func=cmd_stats)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
