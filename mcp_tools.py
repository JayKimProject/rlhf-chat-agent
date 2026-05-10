"""
MCP Tools — example Model Context Protocol tool implementations.

Provides:
  - memory_search    — search long-term memory for relevant interactions
  - memory_stats     — get stats about what the agent has learned
  - web_search       — placeholder for real web search integration
  - calculator       — evaluate simple math expressions safely

Wire tools into the agent:
  from mcp_tools import register_all_tools
  register_all_tools(agent)
"""

from __future__ import annotations

import ast
import operator
import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent import RLHFChatAgent


# ── Tool schemas (MCP / Anthropic tool_use format) ────────────────────────────

MEMORY_SEARCH_SCHEMA = {
    "name": "memory_search",
    "description": "Search the agent's long-term memory for past interactions related to a query.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query to find relevant past conversations",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of results (default: 5)",
                "default": 5,
            },
        },
        "required": ["query"],
    },
}

MEMORY_STATS_SCHEMA = {
    "name": "memory_stats",
    "description": "Get statistics about the agent's learned memory and preferences.",
    "input_schema": {
        "type": "object",
        "properties": {},
    },
}

CALCULATOR_SCHEMA = {
    "name": "calculator",
    "description": "Evaluate a safe mathematical expression. Supports +, -, *, /, **, sqrt, abs, round.",
    "input_schema": {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Math expression to evaluate, e.g. '2 ** 10' or 'round(3.14159, 2)'",
            }
        },
        "required": ["expression"],
    },
}

DATETIME_SCHEMA = {
    "name": "get_datetime",
    "description": "Get the current date and time.",
    "input_schema": {
        "type": "object",
        "properties": {
            "timezone": {
                "type": "string",
                "description": "Timezone name (e.g. 'UTC', 'US/Eastern'). Default: UTC.",
                "default": "UTC",
            }
        },
    },
}


# ── Tool handlers ─────────────────────────────────────────────────────────────

def _handle_memory_search(agent: "RLHFChatAgent", inp: dict) -> str:
    query = inp.get("query", "")
    limit = inp.get("limit", 5)
    results = agent.lt.retrieve_similar(query, limit=limit)
    if not results:
        return "No relevant memories found."
    lines = []
    for r in results:
        lines.append(
            f"[rated {r['reward']}/5] Q: {r['user_msg'][:100]}\n"
            f"  A: {r['assistant_msg'][:200]}"
        )
    return "\n\n".join(lines)


def _handle_memory_stats(agent: "RLHFChatAgent", _inp: dict) -> str:
    stats = agent.lt.global_stats()
    prefs = agent.lt.get_preferences(min_weight=0.8)
    lines = [
        f"Total interactions: {stats['total_interactions']}",
        f"Average reward: {stats['avg_reward']}/5" if stats["avg_reward"] else "Average reward: N/A",
        f"Sessions: {stats['sessions']}",
        f"Policy version: {stats['policy_version']}",
        f"Preferences learned: {stats['preferences_learned']}",
        f"Corrections given: {stats['corrections_given']}",
    ]
    if prefs:
        lines.append("\nTop preferences:")
        for p in prefs[:5]:
            lines.append(f"  [{p['category']}] {p['pattern']}")
    return "\n".join(lines)


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}

_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "sqrt": lambda x: x ** 0.5,
    "min": min,
    "max": max,
}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    elif isinstance(node, ast.Constant):
        return node.value
    elif isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.operand))
    elif isinstance(node, ast.Call):
        func_name = node.func.id if isinstance(node.func, ast.Name) else None
        if func_name in _SAFE_FUNCS:
            args = [_safe_eval(a) for a in node.args]
            return _SAFE_FUNCS[func_name](*args)
    raise ValueError(f"Unsafe expression: {ast.dump(node)}")


def _handle_calculator(_agent, inp: dict) -> str:
    expr = inp.get("expression", "")
    try:
        tree = ast.parse(expr, mode="eval")
        result = _safe_eval(tree)
        return str(result)
    except Exception as e:
        return f"Error: {e}"


def _handle_datetime(_agent, inp: dict) -> str:
    tz_name = inp.get("timezone", "UTC")
    now = datetime.datetime.now(datetime.timezone.utc)
    return f"Current datetime (UTC): {now.strftime('%Y-%m-%d %H:%M:%S UTC')}"


# ── Registration helper ────────────────────────────────────────────────────────

def register_all_tools(agent: "RLHFChatAgent") -> None:
    """Register all built-in MCP tools with the agent."""
    agent.register_mcp_tool(MEMORY_SEARCH_SCHEMA, lambda inp: _handle_memory_search(agent, inp))
    agent.register_mcp_tool(MEMORY_STATS_SCHEMA, lambda inp: _handle_memory_stats(agent, inp))
    agent.register_mcp_tool(CALCULATOR_SCHEMA, lambda inp: _handle_calculator(agent, inp))
    agent.register_mcp_tool(DATETIME_SCHEMA, lambda inp: _handle_datetime(agent, inp))
