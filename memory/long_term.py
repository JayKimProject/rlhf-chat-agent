"""
Long-Term Memory — SQLite-backed persistent store.

Persists across all sessions. Stores:
  interactions  — every (user_msg, assistant_msg, reward, correction)
  preferences   — extracted user preference patterns
  policy_log    — history of system prompt versions
  sessions      — session-level summaries

Full-text search via SQLite FTS5 enables semantic-ish retrieval.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SCHEMA = """
-- Every rated exchange
CREATE TABLE IF NOT EXISTS interactions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT    NOT NULL,
    user_msg     TEXT    NOT NULL,
    assistant_msg TEXT   NOT NULL,
    reward       REAL    NOT NULL,
    correction   TEXT    DEFAULT NULL,
    tags         TEXT    DEFAULT '[]',
    created_at   TEXT    NOT NULL
);

-- Extracted preference patterns
CREATE TABLE IF NOT EXISTS preferences (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    category    TEXT    NOT NULL,
    pattern     TEXT    NOT NULL,
    evidence    TEXT    DEFAULT '',
    weight      REAL    DEFAULT 1.0,
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL
);

-- Policy version history
CREATE TABLE IF NOT EXISTS policy_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    version       INTEGER NOT NULL,
    system_prompt TEXT    NOT NULL,
    rationale     TEXT    DEFAULT '',
    interactions_seen INTEGER DEFAULT 0,
    avg_reward_before REAL DEFAULT NULL,
    created_at    TEXT    NOT NULL
);

-- Session summaries
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT    NOT NULL UNIQUE,
    turns       INTEGER DEFAULT 0,
    avg_reward  REAL    DEFAULT NULL,
    summary     TEXT    DEFAULT '',
    created_at  TEXT    NOT NULL,
    closed_at   TEXT    DEFAULT NULL
);

-- Full-text search over interactions
CREATE VIRTUAL TABLE IF NOT EXISTS interactions_fts USING fts5(
    user_msg, assistant_msg, correction,
    content=interactions, content_rowid=id
);

CREATE TRIGGER IF NOT EXISTS int_ai AFTER INSERT ON interactions BEGIN
    INSERT INTO interactions_fts(rowid, user_msg, assistant_msg, correction)
    VALUES (new.id, new.user_msg, new.assistant_msg, COALESCE(new.correction,''));
END;
"""

_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_reward    ON interactions(reward DESC);
CREATE INDEX IF NOT EXISTS idx_session   ON interactions(session_id);
CREATE INDEX IF NOT EXISTS idx_created   ON interactions(created_at DESC);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class LongTermMemory:
    """
    Persistent RLHF memory store.

    Key operations:
      store_interaction()  — save a rated exchange
      retrieve_similar()   — FTS5 search for relevant past interactions
      top_interactions()   — highest-rated examples for few-shot
      store_preference()   — save a learned pattern
      get_preferences()    — retrieve all patterns for policy injection
      save_policy()        — snapshot a system prompt version
      current_policy()     — get the latest system prompt
    """

    def __init__(self, db_path: str | Path = ".rlhf_memory.db"):
        self._path = str(Path(db_path).resolve())
        self._init()

    def _init(self) -> None:
        with self._conn() as conn:
            conn.executescript(_SCHEMA)
            conn.executescript(_INDEXES)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self._path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ── Interactions ──────────────────────────────────────────────────────────

    def store_interaction(
        self,
        session_id: str,
        user_msg: str,
        assistant_msg: str,
        reward: float,
        correction: str | None = None,
        tags: list[str] | None = None,
    ) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                """INSERT INTO interactions
                   (session_id, user_msg, assistant_msg, reward, correction, tags, created_at)
                   VALUES (?,?,?,?,?,?,?)""",
                (session_id, user_msg, assistant_msg, reward,
                 correction, json.dumps(tags or []), _now()),
            )
            return cur.lastrowid

    def retrieve_similar(self, query: str, limit: int = 5, min_reward: float = 3.0) -> list[dict]:
        """FTS5 search: return past interactions relevant to *query*."""
        with self._conn() as conn:
            try:
                rows = conn.execute(
                    """SELECT i.id, i.user_msg, i.assistant_msg, i.reward, i.correction
                       FROM interactions_fts f
                       JOIN interactions i ON f.rowid = i.id
                       WHERE interactions_fts MATCH ?
                         AND i.reward >= ?
                       ORDER BY rank
                       LIMIT ?""",
                    (query, min_reward, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = conn.execute(
                    """SELECT id, user_msg, assistant_msg, reward, correction
                       FROM interactions
                       WHERE (user_msg LIKE ? OR assistant_msg LIKE ?)
                         AND reward >= ?
                       ORDER BY reward DESC LIMIT ?""",
                    (f"%{query[:40]}%", f"%{query[:40]}%", min_reward, limit),
                ).fetchall()
        return [dict(r) for r in rows]

    def top_interactions(self, limit: int = 8) -> list[dict]:
        """Return highest-rated interactions — used as few-shot examples."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT user_msg, assistant_msg, reward, correction
                   FROM interactions
                   WHERE reward >= 4
                   ORDER BY reward DESC, created_at DESC
                   LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def low_interactions(self, limit: int = 5) -> list[dict]:
        """Return lowest-rated interactions — used to understand what to avoid."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT user_msg, assistant_msg, reward, correction
                   FROM interactions
                   WHERE reward <= 2
                   ORDER BY reward ASC, created_at DESC
                   LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def corrections(self, limit: int = 20) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT user_msg, assistant_msg, correction, reward
                   FROM interactions
                   WHERE correction IS NOT NULL AND correction != ''
                   ORDER BY created_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def total_interactions(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]

    def avg_reward_trend(self, last_n: int = 20) -> list[float]:
        """Return reward values for the last N interactions (chronological)."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT reward FROM interactions ORDER BY id DESC LIMIT ?", (last_n,)
            ).fetchall()
        return [r["reward"] for r in reversed(rows)]

    # ── Preferences ───────────────────────────────────────────────────────────

    def store_preference(
        self,
        category: str,
        pattern: str,
        evidence: str = "",
        weight: float = 1.0,
    ) -> int:
        now = _now()
        with self._conn() as conn:
            # Upsert: update if category+pattern already exists
            existing = conn.execute(
                "SELECT id, weight FROM preferences WHERE category=? AND pattern=?",
                (category, pattern),
            ).fetchone()
            if existing:
                new_weight = min(5.0, existing["weight"] + 0.5)
                conn.execute(
                    "UPDATE preferences SET weight=?, updated_at=? WHERE id=?",
                    (new_weight, now, existing["id"]),
                )
                return existing["id"]
            cur = conn.execute(
                """INSERT INTO preferences (category, pattern, evidence, weight, created_at, updated_at)
                   VALUES (?,?,?,?,?,?)""",
                (category, pattern, evidence, weight, now, now),
            )
            return cur.lastrowid

    def get_preferences(self, min_weight: float = 0.5) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT category, pattern, evidence, weight FROM preferences WHERE weight >= ? ORDER BY weight DESC",
                (min_weight,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Policy versioning ─────────────────────────────────────────────────────

    def save_policy(
        self,
        system_prompt: str,
        rationale: str = "",
        avg_reward_before: float | None = None,
    ) -> int:
        version = self.policy_version() + 1
        with self._conn() as conn:
            cur = conn.execute(
                """INSERT INTO policy_log (version, system_prompt, rationale, interactions_seen, avg_reward_before, created_at)
                   VALUES (?,?,?,?,?,?)""",
                (version, system_prompt, rationale, self.total_interactions(), avg_reward_before, _now()),
            )
            return cur.lastrowid

    def current_policy(self) -> str | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT system_prompt FROM policy_log ORDER BY version DESC LIMIT 1"
            ).fetchone()
        return row["system_prompt"] if row else None

    def policy_version(self) -> int:
        with self._conn() as conn:
            row = conn.execute("SELECT MAX(version) as v FROM policy_log").fetchone()
        return row["v"] or 0

    def policy_history(self, limit: int = 5) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT version, rationale, interactions_seen, avg_reward_before, created_at
                   FROM policy_log ORDER BY version DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Sessions ──────────────────────────────────────────────────────────────

    def open_session(self, session_id: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO sessions (session_id, created_at) VALUES (?,?)",
                (session_id, _now()),
            )

    def close_session(self, session_id: str, turns: int, avg_reward: float | None, summary: str = "") -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE sessions SET turns=?, avg_reward=?, summary=?, closed_at=? WHERE session_id=?",
                (turns, avg_reward, summary, _now(), session_id),
            )

    # ── Stats ─────────────────────────────────────────────────────────────────

    def global_stats(self) -> dict:
        with self._conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]
            avg = conn.execute("SELECT AVG(reward) FROM interactions").fetchone()[0]
            sessions = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            prefs = conn.execute("SELECT COUNT(*) FROM preferences").fetchone()[0]
            policy_v = conn.execute("SELECT MAX(version) FROM policy_log").fetchone()[0]
            corrections = conn.execute(
                "SELECT COUNT(*) FROM interactions WHERE correction IS NOT NULL AND correction != ''"
            ).fetchone()[0]
        return {
            "total_interactions": total,
            "avg_reward": round(avg, 2) if avg else None,
            "sessions": sessions,
            "preferences_learned": prefs,
            "policy_version": policy_v or 0,
            "corrections_given": corrections,
        }
