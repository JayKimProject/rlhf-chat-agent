"""
Feedback — structured human feedback on a single assistant response.

Supports:
  Explicit:  rating (1-5), optional correction text, optional tags
  Implicit:  follow-up question signals confusion; short follow-up signals satisfaction
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


FEEDBACK_TAGS = [
    "too_long",
    "too_short",
    "wrong_facts",
    "off_topic",
    "not_helpful",
    "too_formal",
    "too_casual",
    "good_examples",
    "clear_explanation",
    "great_structure",
]


@dataclass
class Feedback:
    reward: float                       # 1-5 (1=very bad, 5=excellent)
    correction: Optional[str] = None   # user's preferred response or note
    tags: list[str] = field(default_factory=list)
    implicit: bool = False              # True if inferred, not explicit

    @property
    def normalized(self) -> float:
        """Reward normalized to [0, 1]."""
        return (self.reward - 1) / 4.0

    @property
    def is_positive(self) -> bool:
        return self.reward >= 4

    @property
    def is_negative(self) -> bool:
        return self.reward <= 2

    def __repr__(self) -> str:
        stars = "★" * int(self.reward) + "☆" * (5 - int(self.reward))
        return f"Feedback({stars} reward={self.reward} correction={bool(self.correction)} tags={self.tags})"


class FeedbackCollector:
    """
    Parses raw feedback input (string from terminal or dict from API)
    into a structured Feedback object.

    Input formats supported:
      "5"                    → reward=5
      "4 too long"           → reward=4, tag=too_long
      "2 the answer was wrong, it should be X"  → reward=2, correction="it should be X"
      {"reward": 4, "correction": "...", "tags": ["too_long"]}
    """

    def parse(self, raw: str | dict) -> Feedback:
        if isinstance(raw, dict):
            return Feedback(
                reward=float(raw.get("reward", 3)),
                correction=raw.get("correction"),
                tags=raw.get("tags", []),
            )
        return self._parse_text(str(raw).strip())

    def _parse_text(self, text: str) -> Feedback:
        if not text:
            return Feedback(reward=3.0, implicit=True)

        parts = text.split(None, 1)
        # First token: rating
        try:
            reward = float(parts[0])
            reward = max(1.0, min(5.0, reward))
        except ValueError:
            # Non-numeric first token: treat whole string as correction
            return Feedback(reward=3.0, correction=text)

        correction = None
        tags: list[str] = []

        if len(parts) > 1:
            rest = parts[1].strip()
            # Check for known tags
            words = rest.lower().split()
            for tag in FEEDBACK_TAGS:
                tag_words = tag.replace("_", " ").split()
                if any(w in words for w in tag_words):
                    tags.append(tag)
            # Anything remaining is a correction
            remaining = rest
            for tag in tags:
                remaining = remaining.replace(tag.replace("_", " "), "").replace(tag, "")
            remaining = remaining.strip(" ,.")
            if remaining:
                correction = remaining

        return Feedback(reward=reward, correction=correction or None, tags=tags)

    def infer_implicit(self, follow_up_msg: str, prev_response_len: int) -> Feedback | None:
        """
        Infer rough feedback from a follow-up message without explicit rating.
        Returns None if no signal is detectable.
        """
        low_satisfaction = ["what?", "that's wrong", "no,", "incorrect", "not helpful",
                            "that didn't answer", "i asked about", "nevermind", "forget it"]
        high_satisfaction = ["thanks", "perfect", "exactly", "great", "that helps",
                             "got it", "makes sense", "nice", "excellent"]

        fl = follow_up_msg.lower()

        if any(phrase in fl for phrase in low_satisfaction):
            return Feedback(reward=2.0, implicit=True)
        if any(phrase in fl for phrase in high_satisfaction):
            return Feedback(reward=5.0, implicit=True)

        return None
