"""
Policy Updater — evolves the system prompt based on accumulated feedback.

Reads from long-term memory:
  - preference patterns (good/bad)
  - top-rated interactions (few-shot examples)
  - correction history

Uses Claude to synthesize a new, improved system prompt.
Versions are stored in policy_log so you can roll back.
"""

from __future__ import annotations

import re
import json
from typing import Optional

import anthropic

from memory.long_term import LongTermMemory

MODEL = "claude-opus-4-7"

_DEFAULT_SYSTEM = """You are a helpful, knowledgeable, and friendly assistant.
You give clear, accurate, and concise answers tailored to each user's needs."""

_EVOLUTION_PROMPT = """You are a meta-learning system that improves an AI assistant's system prompt
based on accumulated human feedback.

You will receive:
1. The current system prompt
2. Learned preference patterns (what works / what to avoid)
3. High-rated example interactions
4. Recent corrections the user made

Your task: Write an improved system prompt that incorporates these learnings.

Rules:
- Keep it concise (under 300 words)
- Be specific about style, tone, and behavior
- Include 2-3 concrete behavioral guidelines derived from feedback
- Do NOT include example Q&A pairs in the prompt itself
- Do NOT reference "this prompt" or "you are an AI"

Return JSON: {"system_prompt": "...", "changes_made": ["..."], "rationale": "..."}"""


class PolicyUpdater:
    """
    Evolves the system prompt using Claude + accumulated feedback history.
    """

    MIN_INTERACTIONS_TO_UPDATE = 5

    def __init__(self, client: anthropic.Anthropic, long_term: LongTermMemory):
        self.client = client
        self.lt = long_term

    def current_prompt(self) -> str:
        return self.lt.current_policy() or _DEFAULT_SYSTEM

    def should_update(self) -> bool:
        total = self.lt.total_interactions()
        version = self.lt.policy_version()
        # Update every N interactions (first update at MIN, then every 10 more)
        threshold = self.MIN_INTERACTIONS_TO_UPDATE + version * 10
        return total >= threshold

    def update(self, force: bool = False) -> Optional[dict]:
        """
        Analyze feedback history and evolve the system prompt.
        Returns update summary or None if skipped.
        """
        if not force and not self.should_update():
            return None

        current = self.current_prompt()
        prefs = self.lt.get_preferences(min_weight=0.8)
        top = self.lt.top_interactions(limit=5)
        corrections = self.lt.corrections(limit=10)
        trend = self.lt.avg_reward_trend(last_n=20)
        avg_reward = sum(trend) / len(trend) if trend else None

        # Organize preferences by category
        good_patterns = [p["pattern"] for p in prefs if p["category"] in ("good_pattern", "preference")]
        avoid_patterns = [p["pattern"] for p in prefs if p["category"] == "avoid_pattern"]
        user_facts = [p["pattern"] for p in prefs if p["category"] == "user_fact"]

        # Build analysis context
        context_parts = [f"CURRENT SYSTEM PROMPT:\n{current}\n"]

        if good_patterns:
            context_parts.append("PATTERNS THAT WORK WELL:\n" + "\n".join(f"- {p}" for p in good_patterns[:8]))

        if avoid_patterns:
            context_parts.append("PATTERNS TO AVOID:\n" + "\n".join(f"- {p}" for p in avoid_patterns[:6]))

        if user_facts:
            context_parts.append("USER FACTS TO REMEMBER:\n" + "\n".join(f"- {p}" for p in user_facts[:5]))

        if corrections:
            correction_lines = []
            for c in corrections[:6]:
                correction_lines.append(
                    f"  User corrected: \"{c['assistant_msg'][:100]}\" → \"{c['correction'][:150]}\""
                )
            context_parts.append("RECENT CORRECTIONS:\n" + "\n".join(correction_lines))

        if top:
            example_lines = []
            for ex in top[:3]:
                example_lines.append(f"  Q: {ex['user_msg'][:80]} → rated {ex['reward']}/5")
            context_parts.append("HIGH-RATED INTERACTIONS:\n" + "\n".join(example_lines))

        if avg_reward:
            context_parts.append(f"CURRENT AVG REWARD (last 20 turns): {avg_reward:.2f}/5")

        context = "\n\n".join(context_parts)

        try:
            resp = self.client.messages.create(
                model=MODEL,
                max_tokens=1024,
                system=_EVOLUTION_PROMPT,
                messages=[{"role": "user", "content": context}],
            )
            for block in resp.content:
                if hasattr(block, "text"):
                    raw = re.sub(r"```json\s*|\s*```", "", block.text).strip()
                    data = json.loads(raw)
                    new_prompt = data.get("system_prompt", "").strip()
                    if new_prompt and new_prompt != current:
                        self.lt.save_policy(
                            system_prompt=new_prompt,
                            rationale=data.get("rationale", ""),
                            avg_reward_before=avg_reward,
                        )
                        return {
                            "new_prompt": new_prompt,
                            "changes": data.get("changes_made", []),
                            "rationale": data.get("rationale", ""),
                            "version": self.lt.policy_version(),
                        }
        except Exception:
            pass

        return None

    def initialize(self) -> None:
        """Save the default prompt as v1 if no policy exists yet."""
        if self.lt.policy_version() == 0:
            self.lt.save_policy(
                system_prompt=_DEFAULT_SYSTEM,
                rationale="Initial default policy",
            )
