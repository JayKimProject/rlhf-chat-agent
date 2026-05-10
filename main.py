#!/usr/bin/env python3
"""
RLHF Chat Agent — entry point.

Usage:
  python main.py                  # interactive chat (default)
  python main.py --best-of 3      # generate 3 responses, pick best-scored
  python main.py --db my.db       # use a specific memory database
  python main.py --no-mcp         # disable MCP tool registration
  python main.py --stats          # print global stats and exit
  python main.py --reset-policy   # reset to default system prompt
"""

import argparse
import os
import sys

import anthropic
from dotenv import load_dotenv

load_dotenv()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RLHF Chat Agent")
    p.add_argument("--best-of", type=int, default=1, help="Best-of-N response selection (default: 1)")
    p.add_argument("--db", default=".rlhf_memory.db", help="SQLite memory database path")
    p.add_argument("--no-mcp", action="store_true", help="Disable MCP tools")
    p.add_argument("--stats", action="store_true", help="Print stats and exit")
    p.add_argument("--reset-policy", action="store_true", help="Reset system prompt to default")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY not set. Copy .env.example to .env and add your key.")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)

    from agent import RLHFChatAgent
    from memory.long_term import LongTermMemory

    if args.stats:
        lt = LongTermMemory(db_path=args.db)
        stats = lt.global_stats()
        print("\n=== RLHF Memory Stats ===")
        for k, v in stats.items():
            print(f"  {k}: {v}")
        prefs = lt.get_preferences(min_weight=0.8)
        if prefs:
            print(f"\nTop {min(5, len(prefs))} preferences:")
            for p in prefs[:5]:
                print(f"  [{p['category']}] {p['pattern']}")
        sys.exit(0)

    if args.reset_policy:
        lt = LongTermMemory(db_path=args.db)
        from rlhf.policy import _DEFAULT_SYSTEM
        lt.save_policy(system_prompt=_DEFAULT_SYSTEM, rationale="Manual reset")
        print(f"Policy reset to default (now v{lt.policy_version()})")
        sys.exit(0)

    agent = RLHFChatAgent(
        client=client,
        db_path=args.db,
        best_of_n=args.best_of,
    )

    if not args.no_mcp:
        from mcp_tools import register_all_tools
        register_all_tools(agent)

    from ui.terminal import TerminalUI
    ui = TerminalUI(agent)
    ui.run()


if __name__ == "__main__":
    main()
