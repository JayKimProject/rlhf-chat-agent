"""
Short-Term Memory — sliding window conversation buffer.

Holds the last N turns of the current session.
Tracks per-turn rewards so the reward model can see which responses
in this session were rated highly vs poorly.
"""

from __future__ import annotations

import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


@dataclass
class Turn:
    role: str                       # "user" | "assistant"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    reward: Optional[float] = None  # 1-5 rating, set after feedback
    correction: Optional[str] = None
    tags: list[str] = field(default_factory=list)

    def to_api_message(self) -> dict:
        return {"role": self.role, "content": self.content}


class ShortTermMemory:
    """
    Sliding window of the current session's conversation.

    max_turns controls how far back Claude can see. Older turns are
    dropped from context but their rewards are still visible to the
    reward model for intra-session learning.
    """

    def __init__(self, max_turns: int = 20):
        self.session_id: str = str(uuid.uuid4())
        self.max_turns = max_turns
        self._turns: deque[Turn] = deque()
        self._all_turns: list[Turn] = []   # full history (not windowed)
        self.turn_count: int = 0

    # ── Write ─────────────────────────────────────────────────────────────────

    def add_user(self, content: str) -> Turn:
        t = Turn(role="user", content=content)
        self._push(t)
        return t

    def add_assistant(self, content: str) -> Turn:
        t = Turn(role="assistant", content=content)
        self._push(t)
        return t

    def _push(self, turn: Turn) -> None:
        self._turns.append(turn)
        self._all_turns.append(turn)
        self.turn_count += 1
        # Keep window size
        while len(self._turns) > self.max_turns * 2:  # *2: user+assistant pairs
            self._turns.popleft()

    def set_last_reward(self, reward: float, correction: str | None = None, tags: list[str] | None = None) -> None:
        """Apply feedback to the most recent assistant turn."""
        for t in reversed(self._all_turns):
            if t.role == "assistant":
                t.reward = reward
                t.correction = correction
                t.tags = tags or []
                break

    # ── Read ──────────────────────────────────────────────────────────────────

    def get_messages(self) -> list[dict]:
        """Return windowed turns as Claude API message dicts."""
        return [t.to_api_message() for t in self._turns]

    def last_assistant_turn(self) -> Turn | None:
        for t in reversed(self._all_turns):
            if t.role == "assistant":
                return t
        return None

    def last_user_turn(self) -> Turn | None:
        for t in reversed(self._all_turns):
            if t.role == "user":
                return t
        return None

    def rated_pairs(self) -> list[tuple[str, str, float]]:
        """Return (user_msg, assistant_msg, reward) for all rated exchanges."""
        pairs = []
        turns = self._all_turns
        for i, t in enumerate(turns):
            if t.role == "assistant" and t.reward is not None:
                user_msg = ""
                if i > 0 and turns[i - 1].role == "user":
                    user_msg = turns[i - 1].content
                pairs.append((user_msg, t.content, t.reward))
        return pairs

    def session_avg_reward(self) -> float | None:
        rewards = [t.reward for t in self._all_turns if t.reward is not None]
        return sum(rewards) / len(rewards) if rewards else None

    def stats(self) -> dict:
        rewards = [t.reward for t in self._all_turns if t.reward is not None]
        return {
            "session_id": self.session_id,
            "total_turns": self.turn_count,
            "rated_turns": len(rewards),
            "avg_reward": round(sum(rewards) / len(rewards), 2) if rewards else None,
            "corrections": sum(1 for t in self._all_turns if t.correction),
        }

    def clear(self) -> None:
        self._turns.clear()
        self._all_turns.clear()
        self.session_id = str(uuid.uuid4())
        self.turn_count = 0
