"""
memory/store.py
─────────────────────────────────────────────────────────────────────────────
Persistent memory layer for all topologies.

Three memory tiers:
  1. Short-term  – current session messages (in-process list)
  2. Long-term   – SQLite: per-user conversation history across sessions
  3. Semantic    – SQLite: key facts extracted by LLM from each conversation

API:
  store = MemoryStore(user_id="alice")
  store.add_turn(topology, user_msg, assistant_msg, metadata)
  store.get_history(topology, last_n)
  store.get_facts()
  store.save_fact(key, value)
  store.clear_session()
  store.export_json()
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any
from dataclasses import dataclass, asdict


# ── Data classes ──────────────────────────────────────────────────────────
@dataclass
class Turn:
    id: int
    user_id: str
    topology: str
    timestamp: float
    user_msg: str
    assistant_msg: str
    metadata: dict   # route taken, nodes visited, worker outputs, etc.


@dataclass
class Fact:
    key: str
    value: str
    source_topology: str
    updated_at: float


# ── Store ──────────────────────────────────────────────────────────────────
class MemoryStore:
    DB_PATH = Path("memory/chat_memory.db")

    def __init__(self, user_id: str = "default"):
        self.user_id = user_id
        self._session_messages: list[dict] = []   # short-term buffer
        self.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # ── DB init ───────────────────────────────────────────────────────────
    def _init_db(self):
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS turns (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id       TEXT    NOT NULL,
                    topology      TEXT    NOT NULL,
                    timestamp     REAL    NOT NULL,
                    user_msg      TEXT    NOT NULL,
                    assistant_msg TEXT    NOT NULL,
                    metadata      TEXT    NOT NULL DEFAULT '{}'
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS facts (
                    user_id          TEXT NOT NULL,
                    key              TEXT NOT NULL,
                    value            TEXT NOT NULL,
                    source_topology  TEXT NOT NULL,
                    updated_at       REAL NOT NULL,
                    PRIMARY KEY (user_id, key)
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_turns_user ON turns(user_id, topology)")

    def _conn(self):
        return sqlite3.connect(self.DB_PATH)

    # ── Short-term (session) ──────────────────────────────────────────────
    def push_session(self, role: str, content: str):
        """Add a message to the in-memory session buffer."""
        self._session_messages.append({"role": role, "content": content})

    def get_session_messages(self) -> list[dict]:
        return list(self._session_messages)

    def clear_session(self):
        self._session_messages.clear()

    # ── Long-term (SQLite turns) ──────────────────────────────────────────
    def add_turn(
        self,
        topology: str,
        user_msg: str,
        assistant_msg: str,
        metadata: dict | None = None,
    ) -> int:
        """Persist a completed turn and update session buffer."""
        meta = json.dumps(metadata or {})
        ts = time.time()
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO turns(user_id,topology,timestamp,user_msg,assistant_msg,metadata) "
                "VALUES (?,?,?,?,?,?)",
                (self.user_id, topology, ts, user_msg, assistant_msg, meta),
            )
            row_id = cur.lastrowid
        # Mirror into session buffer
        self.push_session("user", user_msg)
        self.push_session("assistant", assistant_msg)
        return row_id

    def get_history(
        self,
        topology: str | None = None,
        last_n: int = 20,
    ) -> list[Turn]:
        """Retrieve recent turns, optionally filtered by topology."""
        query = "SELECT id,user_id,topology,timestamp,user_msg,assistant_msg,metadata FROM turns WHERE user_id=?"
        params: list[Any] = [self.user_id]
        if topology:
            query += " AND topology=?"
            params.append(topology)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(last_n)
        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            Turn(
                id=r[0], user_id=r[1], topology=r[2], timestamp=r[3],
                user_msg=r[4], assistant_msg=r[5],
                metadata=json.loads(r[6]),
            )
            for r in reversed(rows)
        ]

    def get_all_topologies_used(self) -> list[str]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT topology FROM turns WHERE user_id=? ORDER BY topology",
                (self.user_id,)
            ).fetchall()
        return [r[0] for r in rows]

    def count_turns(self, topology: str | None = None) -> int:
        query = "SELECT COUNT(*) FROM turns WHERE user_id=?"
        params: list[Any] = [self.user_id]
        if topology:
            query += " AND topology=?"
            params.append(topology)
        with self._conn() as conn:
            return conn.execute(query, params).fetchone()[0]

    def delete_turn(self, turn_id: int):
        with self._conn() as conn:
            conn.execute("DELETE FROM turns WHERE id=? AND user_id=?", (turn_id, self.user_id))

    def clear_history(self, topology: str | None = None):
        if topology:
            with self._conn() as conn:
                conn.execute("DELETE FROM turns WHERE user_id=? AND topology=?", (self.user_id, topology))
        else:
            with self._conn() as conn:
                conn.execute("DELETE FROM turns WHERE user_id=?", (self.user_id,))
        self.clear_session()

    # ── Semantic facts ────────────────────────────────────────────────────
    def save_fact(self, key: str, value: str, source_topology: str = "manual"):
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO facts(user_id,key,value,source_topology,updated_at) VALUES(?,?,?,?,?)",
                (self.user_id, key, value, source_topology, time.time()),
            )

    def get_facts(self) -> list[Fact]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT key,value,source_topology,updated_at FROM facts WHERE user_id=? ORDER BY updated_at DESC",
                (self.user_id,)
            ).fetchall()
        return [Fact(key=r[0], value=r[1], source_topology=r[2], updated_at=r[3]) for r in rows]

    def delete_fact(self, key: str):
        with self._conn() as conn:
            conn.execute("DELETE FROM facts WHERE user_id=? AND key=?", (self.user_id, key))

    def facts_as_context(self) -> str:
        """Format facts as a compact context string for injection into prompts."""
        facts = self.get_facts()
        if not facts:
            return ""
        lines = [f"- {f.key}: {f.value}" for f in facts]
        return "Known facts about this user/session:\n" + "\n".join(lines)

    # ── Export ────────────────────────────────────────────────────────────
    def export_json(self) -> str:
        history = [asdict(t) for t in self.get_history(last_n=500)]
        facts = [asdict(f) for f in self.get_facts()]
        return json.dumps({"user_id": self.user_id, "history": history, "facts": facts}, indent=2)

    # ── Context window builder ────────────────────────────────────────────
    def build_context_messages(
        self,
        topology: str,
        last_n: int = 6,
    ) -> list[dict]:
        """
        Return a list of {role, content} dicts suitable for injection
        into any graph as prior-conversation context.
        """
        turns = self.get_history(topology=topology, last_n=last_n)
        msgs = []
        for t in turns:
            msgs.append({"role": "user",      "content": t.user_msg})
            msgs.append({"role": "assistant", "content": t.assistant_msg})
        return msgs
