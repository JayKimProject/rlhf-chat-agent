"""
RLHFChatAgent — main agent orchestrator.

Per-turn flow:
  1. Build context from short + long-term memory + policy
  2. Generate response (optionally Best-of-N with reward model)
  3. Collect human feedback
  4. Store interaction in long-term memory
  5. Infer implicit feedback from next message
  6. Periodically evolve system prompt (policy update)
  7. Summarize session on exit → episodic memory

MCP tools are registered at startup via an mcp_tools dict and injected
into every Claude call as standard tool use.
"""

from __future__ import annotations

import os
from typing import Optional

import anthropic

from memory.short_term import ShortTermMemory
from memory.long_term import LongTermMemory
from memory.episodic import EpisodicMemory
from rlhf.feedback import FeedbackCollector, Feedback
from rlhf.reward_model import RewardModel
from rlhf.policy import PolicyUpdater

MODEL = "claude-opus-4-7"
BEST_OF_N = int(os.getenv("BEST_OF_N", "1"))  # Generate N responses, pick best


class RLHFChatAgent:
    """
    Chat agent that learns from human feedback using RLHF-style training loops.
    """

    def __init__(
        self,
        client: anthropic.Anthropic,
        db_path: str = ".rlhf_memory.db",
        best_of_n: int = BEST_OF_N,
        mcp_tools: Optional[list[dict]] = None,
        mcp_servers: Optional[list[dict]] = None,
    ):
        self.client = client
        self.best_of_n = best_of_n
        self.mcp_tools = mcp_tools or []      # Standard tool schemas for MCP
        self.mcp_servers = mcp_servers or []   # MCP server configs

        # Memory layers
        self.st = ShortTermMemory(max_turns=20)
        self.lt = LongTermMemory(db_path=db_path)
        self.episodic = EpisodicMemory(client=client, long_term=self.lt)

        # RLHF components
        self.reward_model = RewardModel(client=client, long_term=self.lt)
        self.policy = PolicyUpdater(client=client, long_term=self.lt)
        self.feedback_collector = FeedbackCollector()

        # Initialize session and policy
        self.lt.open_session(self.st.session_id)
        self.policy.initialize()

        self._last_response: Optional[str] = None
        self._mcp_handlers: dict = {}

    # ── Context Building ──────────────────────────────────────────────────────

    def _build_system_prompt(self) -> str:
        base = self.policy.current_prompt()

        # Inject learned preferences
        prefs = self.lt.get_preferences(min_weight=1.0)
        if prefs:
            good = [p["pattern"] for p in prefs if p["category"] in ("good_pattern", "preference")][:4]
            avoid = [p["pattern"] for p in prefs if p["category"] == "avoid_pattern"][:3]
            facts = [p["pattern"] for p in prefs if p["category"] == "user_fact"][:3]

            additions = []
            if good:
                additions.append("Effective patterns:\n" + "\n".join(f"- {p}" for p in good))
            if avoid:
                additions.append("Patterns to avoid:\n" + "\n".join(f"- {p}" for p in avoid))
            if facts:
                additions.append("Known user context:\n" + "\n".join(f"- {p}" for p in facts))

            if additions:
                base = base + "\n\n" + "\n\n".join(additions)

        # Inject high-rated examples as few-shot context
        top = self.lt.top_interactions(limit=2)
        if top:
            examples = []
            for ex in top:
                examples.append(f"Example (rated {ex['reward']}/5):\nQ: {ex['user_msg'][:150]}\nA: {ex['assistant_msg'][:300]}")
            base += "\n\nHigh-quality response examples:\n" + "\n\n".join(examples)

        return base

    def _build_messages(self) -> list[dict]:
        return self.st.get_messages()

    # ── Response Generation ───────────────────────────────────────────────────

    def _generate_one(self, system: str, messages: list[dict]) -> str:
        """Generate a single response, handling MCP tool calls if needed."""
        tools = self.mcp_tools if self.mcp_tools else anthropic.NOT_GIVEN

        resp = self.client.messages.create(
            model=MODEL,
            max_tokens=2048,
            system=system,
            messages=messages,
            tools=tools,
            thinking={"type": "adaptive"},
        )

        # Handle tool use loop (MCP tool calls)
        while resp.stop_reason == "tool_use":
            tool_results = []
            for block in resp.content:
                if block.type == "tool_use":
                    result = self._dispatch_mcp_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })

            messages = messages + [
                {"role": "assistant", "content": resp.content},
                {"role": "user", "content": tool_results},
            ]
            resp = self.client.messages.create(
                model=MODEL,
                max_tokens=2048,
                system=system,
                messages=messages,
                tools=tools,
                thinking={"type": "adaptive"},
            )

        # Extract text from response
        for block in resp.content:
            if hasattr(block, "text"):
                return block.text
        return ""

    def _dispatch_mcp_tool(self, tool_name: str, tool_input: dict) -> str:
        """
        Route a tool call to the registered MCP handler.
        Override or extend this to wire up real MCP servers.
        """
        handler = self._mcp_handlers.get(tool_name)
        if handler:
            try:
                return str(handler(tool_input))
            except Exception as e:
                return f"Tool error: {e}"
        return f"Unknown tool: {tool_name}"

    def _generate_response(self, user_msg: str) -> str:
        system = self._build_system_prompt()
        self.st.add_user(user_msg)
        messages = self._build_messages()

        if self.best_of_n <= 1:
            return self._generate_one(system, messages)

        # Best-of-N: generate N candidates, score with reward model, pick best
        candidates = [self._generate_one(system, messages) for _ in range(self.best_of_n)]
        ranked = self.reward_model.rank(user_msg, candidates)
        return ranked[0][0]  # Best candidate text

    # ── MCP Registration ──────────────────────────────────────────────────────

    def register_mcp_tool(self, schema: dict, handler) -> None:
        """
        Register an MCP-compatible tool.
        schema: {"name": ..., "description": ..., "input_schema": {...}}
        handler: callable(input_dict) -> str
        """
        self.mcp_tools.append(schema)
        self._mcp_handlers[schema["name"]] = handler

    # ── Feedback Processing ───────────────────────────────────────────────────

    def apply_feedback(self, raw_feedback: str | dict, user_msg: str, assistant_msg: str) -> Feedback:
        feedback = self.feedback_collector.parse(raw_feedback)

        self.st.set_last_reward(
            reward=feedback.reward,
            correction=feedback.correction,
            tags=feedback.tags,
        )
        self.lt.store_interaction(
            session_id=self.st.session_id,
            user_msg=user_msg,
            assistant_msg=assistant_msg,
            reward=feedback.reward,
            correction=feedback.correction,
            tags=feedback.tags,
        )

        # Trigger policy update if enough feedback has accumulated
        update = self.policy.update()
        if update:
            print(f"\n[Policy updated to v{update['version']}] {update['rationale']}")

        return feedback

    def check_implicit_feedback(self, follow_up: str, prev_user: str, prev_assistant: str) -> Optional[Feedback]:
        prev_len = len(prev_assistant) if prev_assistant else 0
        feedback = self.feedback_collector.infer_implicit(follow_up, prev_len)
        if feedback:
            self.lt.store_interaction(
                session_id=self.st.session_id,
                user_msg=prev_user,
                assistant_msg=prev_assistant,
                reward=feedback.reward,
                tags=["implicit"],
            )
        return feedback

    # ── Main Chat Turn ────────────────────────────────────────────────────────

    def chat(self, user_msg: str) -> str:
        response = self._generate_response(user_msg)
        self.st.add_assistant(response)
        self._last_response = response
        return response

    def end_session(self) -> dict:
        """Summarize session, store episodic memory, return summary."""
        summary = self.episodic.summarize_and_store(self.st)
        return summary

    @property
    def stats(self) -> dict:
        return {
            "session_id": self.st.session_id,
            "turns": self.st.turn_count,
            "session_avg_reward": self.st.session_avg_reward(),
            "policy_version": self.lt.policy_version(),
            "global": self.lt.global_stats(),
            "expected_improvement": self.reward_model.expected_improvement(),
        }
