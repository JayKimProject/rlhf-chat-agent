# RLHF Chat Agent

A chat agent that gets smarter with every conversation through **Reinforcement Learning from Human Feedback (RLHF)**. Rate responses, correct mistakes, and watch the agent's behavior evolve across sessions.

## How It Works

```
User message
    │
    ▼
┌─────────────────────────────────────┐
│  Context Builder                    │
│  ├── System prompt (versioned)      │
│  ├── Short-term memory (last 20)    │
│  ├── Long-term preferences          │
│  └── Few-shot high-rated examples   │
└────────────────┬────────────────────┘
                 │
                 ▼
        Claude (Opus 4.7)
        + MCP Tools
                 │
                 ▼
    Best-of-N selection (optional)
    via Reward Model
                 │
                 ▼
     Human feedback (1-5 rating)
                 │
    ┌────────────┴────────────┐
    │                         │
    ▼                         ▼
Long-Term Memory        Policy Updater
(SQLite + FTS5)         (evolves system prompt
                         every N interactions)
                              │
                              ▼
                      End of session
                      Episodic Memory
                      (Claude extracts
                       key learnings)
```

## Features

- **Three-tier memory**: short-term (session window), long-term (SQLite FTS5), episodic (session summaries)
- **Reward modeling**: Claude scores/ranks responses using past rated examples as reference
- **Policy evolution**: system prompt is versioned and updated by Claude based on accumulated feedback patterns
- **Best-of-N sampling**: generate N candidates, pick the one with the highest predicted reward
- **Implicit feedback**: infers satisfaction from follow-up messages ("thanks" → 5/5, "that's wrong" → 2/5)
- **MCP tools**: memory search, stats, calculator, and datetime built in — add your own with `register_mcp_tool()`

## Setup

```bash
pip install anthropic python-dotenv rich

cp .env.example .env
# Add your ANTHROPIC_API_KEY to .env
```

## Usage

```bash
# Start chatting
python main.py

# Best-of-3 (generate 3 responses, pick highest scored)
python main.py --best-of 3

# View memory stats
python main.py --stats

# Reset system prompt to default
python main.py --reset-policy
```

### In-chat commands

| Command | Description |
|---|---|
| `/feedback 4 too long` | Rate last response with optional note |
| `/stats` | Session + global learning stats |
| `/policy` | Show current (evolved) system prompt |
| `/history` | Policy version history |
| `/tools` | List registered MCP tools |
| `/quit` | End session and save episodic memory |

### Feedback format

```
5                          → 5/5, no notes
4 too_long                 → 4/5, tagged as too_long
2 that's wrong, should be X → 2/5 with correction text
```

**Available tags**: `too_long`, `too_short`, `wrong_facts`, `off_topic`, `not_helpful`, `too_formal`, `too_casual`, `good_examples`, `clear_explanation`, `great_structure`

## Adding MCP Tools

```python
from agent import RLHFChatAgent

agent = RLHFChatAgent(client=client)

agent.register_mcp_tool(
    schema={
        "name": "web_search",
        "description": "Search the web for current information.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    handler=lambda inp: my_search_function(inp["query"]),
)
```

## Project Structure

```
rlhf-chat-agent/
├── main.py              # CLI entry point
├── agent.py             # RLHFChatAgent orchestrator
├── mcp_tools.py         # Built-in MCP tool implementations
├── memory/
│   ├── short_term.py    # Session-level deque memory
│   ├── long_term.py     # SQLite + FTS5 persistent store
│   └── episodic.py      # End-of-session narrative summaries
├── rlhf/
│   ├── feedback.py      # Feedback parsing + implicit inference
│   ├── reward_model.py  # Proxy reward model (Claude-based scoring)
│   └── policy.py        # System prompt evolution
└── ui/
    └── terminal.py      # Rich terminal chat UI
```

## Learning Loop

1. You chat and optionally rate responses (1-5)
2. Ratings are stored in SQLite with the full interaction
3. The reward model uses high/low-rated examples to score future responses
4. Every 5+ interactions, the PolicyUpdater asks Claude to rewrite the system prompt incorporating learned patterns
5. At session end, EpisodicMemory extracts preferences, good/bad patterns, and user facts for future sessions

The agent accumulates knowledge across all sessions via the SQLite database (`.rlhf_memory.db`).
