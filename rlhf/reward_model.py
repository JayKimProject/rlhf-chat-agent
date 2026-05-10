"""
Reward Model — predicts how good a response is before showing it to the user.

Two modes:
  score(context, response)         — single score based on past feedback
  rank(context, candidates)        — rank N candidates, return best

Uses past interactions from long-term memory as reference points.
The model compares a candidate against similar rated examples and
estimates where it falls on the 1-5 scale.
"""

from __future__ import annotations

import re
import json
import statistics
from typing import Optional

import anthropic

from memory.long_term import LongTermMemory

MODEL = "claude-opus-4-7"

_SCORE_PROMPT = """You are a reward model for a chat assistant. Score a candidate response based on
how well it compares to past high-rated and low-rated examples.

Scoring criteria (aligned with past human feedback):
- Accuracy: factually correct, no hallucinations
- Helpfulness: directly answers what was asked
- Clarity: well-structured, appropriate length
- Tone: matches user's style (formal/casual as appropriate)
- Completeness: covers the key points without padding

Return JSON: {"score": <1.0-5.0>, "rationale": "one sentence"}
Score must be a float between 1.0 and 5.0."""

_RANK_PROMPT = """You are a reward model. Rank these candidate responses from best to worst
based on the criteria observed in past human feedback.

Return JSON: {"ranking": [<index_of_best>, <index_of_second_best>, ...], "best_rationale": "..."}
Indices are 0-based."""


class RewardModel:
    """
    Proxy reward model that uses Claude + past feedback to score responses.
    """

    def __init__(
        self,
        client: anthropic.Anthropic,
        long_term: LongTermMemory,
        cache_scores: bool = True,
    ):
        self.client = client
        self.lt = long_term
        self._cache: dict[str, float] = {}

    def score(self, user_msg: str, response: str, context_hint: str = "") -> float:
        """
        Score *response* to *user_msg* based on past feedback. Returns 1.0-5.0.
        """
        cache_key = f"{user_msg[:80]}::{response[:80]}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        # Get similar past interactions as reference
        query = user_msg[:60] + " " + context_hint[:40]
        similar = self.lt.retrieve_similar(query, limit=4)
        top = self.lt.top_interactions(limit=3)
        low = self.lt.low_interactions(limit=2)

        if not similar and not top:
            return 3.0  # No history yet — neutral prior

        # Build reference section
        refs: list[str] = []
        for ex in (top + low)[:5]:
            refs.append(
                f"Past example (rated {ex['reward']}/5):\n"
                f"  Q: {ex['user_msg'][:100]}\n"
                f"  A: {ex['assistant_msg'][:200]}"
            )

        refs_text = "\n\n".join(refs)
        prompt = (
            f"USER MESSAGE:\n{user_msg}\n\n"
            f"CANDIDATE RESPONSE:\n{response}\n\n"
            f"PAST RATED EXAMPLES FOR REFERENCE:\n{refs_text}"
        )

        try:
            response_obj = self.client.messages.create(
                model=MODEL,
                max_tokens=256,
                system=_SCORE_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            for block in response_obj.content:
                if hasattr(block, "text"):
                    raw = re.sub(r"```json\s*|\s*```", "", block.text).strip()
                    data = json.loads(raw)
                    score = float(data.get("score", 3.0))
                    score = max(1.0, min(5.0, score))
                    self._cache[cache_key] = score
                    return score
        except Exception:
            pass

        return 3.0

    def rank(self, user_msg: str, candidates: list[str]) -> list[tuple[str, float]]:
        """
        Rank *candidates* by predicted reward.
        Returns list of (response_text, score) sorted best first.
        """
        if len(candidates) == 1:
            return [(candidates[0], self.score(user_msg, candidates[0]))]

        # Score each independently (fast path)
        scored = [(c, self.score(user_msg, c)) for c in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def expected_improvement(self) -> float:
        """
        Estimate how much the reward model has improved over recent interactions.
        Positive = reward trending up. Negative = trending down.
        """
        trend = self.lt.avg_reward_trend(last_n=20)
        if len(trend) < 4:
            return 0.0
        first_half = statistics.mean(trend[: len(trend) // 2])
        second_half = statistics.mean(trend[len(trend) // 2 :])
        return round(second_half - first_half, 3)
