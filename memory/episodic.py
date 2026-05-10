"""
Episodic Memory — session-level narrative summaries.

After a session ends, Claude summarizes what was discussed, what worked,
and what didn't. These summaries are injected into future sessions as
high-level context so the agent remembers past conversations.
"""

from __future__ import annotations

import re
from pathlib import Path

import anthropic

from .long_term import LongTermMemory
from .short_term import ShortTermMemory

MODEL = "claude-opus-4-7"

_SUMMARIZE_PROMPT = """You are summarizing a completed chat session for long-term memory.

Produce a concise JSON summary:
{
  "topics": ["main topics discussed"],
  "user_preferences_observed": ["things the user seemed to prefer"],
  "response_patterns_that_worked": ["what made high-rated responses good"],
  "response_patterns_to_avoid": ["what made low-rated responses bad"],
  "corrections_made": ["factual or style corrections the user gave"],
  "overall_session_quality": "brief assessment",
  "key_facts_to_remember": ["specific facts about this user to recall in future"]
}

Keep each list item to one clear sentence. Focus on actionable learnings."""


class EpisodicMemory:
    """
    Converts a completed session into a narrative summary stored in long-term memory.
    """

    def __init__(self, client: anthropic.Anthropic, long_term: LongTermMemory):
        self.client = client
        self.lt = long_term

    def summarize_and_store(self, short_term: ShortTermMemory) -> dict:
        """
        Summarize the current session and persist preferences + episode summary.
        Call this when a session ends.
        """
        pairs = short_term.rated_pairs()
        if not pairs:
            return {}

        # Build transcript for Claude to summarize
        transcript_lines = []
        for user_msg, asst_msg, reward in pairs:
            transcript_lines.append(f"[USER] {user_msg[:200]}")
            transcript_lines.append(f"[ASSISTANT] {asst_msg[:400]}")
            transcript_lines.append(f"[REWARD] {reward}/5\n")
        transcript = "\n".join(transcript_lines[:60])

        # Ask Claude to extract learnings
        response = self.client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=_SUMMARIZE_PROMPT,
            messages=[{"role": "user", "content": f"Summarize this session:\n\n{transcript}"}],
        )

        summary_data: dict = {}
        for block in response.content:
            if hasattr(block, "text"):
                raw = re.sub(r"```json\s*|\s*```", "", block.text).strip()
                try:
                    import json
                    summary_data = json.loads(raw)
                except Exception:
                    summary_data = {"raw": block.text[:300]}
                break

        # Store extracted preferences in long-term memory
        for pref in summary_data.get("user_preferences_observed", []):
            self.lt.store_preference("preference", pref, evidence="episodic summary")

        for pattern in summary_data.get("response_patterns_that_worked", []):
            self.lt.store_preference("good_pattern", pattern, evidence="episodic summary", weight=1.5)

        for pattern in summary_data.get("response_patterns_to_avoid", []):
            self.lt.store_preference("avoid_pattern", pattern, evidence="episodic summary", weight=1.0)

        for fact in summary_data.get("key_facts_to_remember", []):
            self.lt.store_preference("user_fact", fact, evidence="episodic summary", weight=2.0)

        # Close the session record
        import json
        self.lt.close_session(
            session_id=short_term.session_id,
            turns=short_term.turn_count,
            avg_reward=short_term.session_avg_reward(),
            summary=json.dumps(summary_data)[:500],
        )

        return summary_data
