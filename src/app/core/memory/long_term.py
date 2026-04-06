from __future__ import annotations

import json
import uuid
from datetime import datetime

import aiosqlite

from app.core.common.logging import get_logger
from app.core.memory.models import MemoryEntry

log = get_logger(__name__)

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    agent_id TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    entry_type TEXT NOT NULL DEFAULT 'fact',
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
"""

CREATE_INDEX = """
CREATE INDEX IF NOT EXISTS idx_memories_session ON memories(session_id);
"""


class LongTermMemory:
    """SQLite-backed cross-session memory store."""

    def __init__(self, db_path: str = "agent_harness.db"):
        self.db_path = db_path
        self._initialized = False

    async def _ensure_table(self) -> None:
        if self._initialized:
            return
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(CREATE_TABLE)
            await db.execute(CREATE_INDEX)
            await db.commit()
        self._initialized = True

    async def add(self, entry: MemoryEntry) -> str:
        await self._ensure_table()
        entry_id = entry.id or str(uuid.uuid4())
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO memories (id, session_id, agent_id, content, entry_type, metadata, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    entry_id,
                    entry.session_id,
                    entry.agent_id,
                    entry.content,
                    entry.entry_type,
                    json.dumps(entry.metadata),
                    entry.created_at.isoformat(),
                ),
            )
            await db.commit()
        return entry_id

    async def get_recent(self, session_id: str, limit: int = 20) -> list[MemoryEntry]:
        await self._ensure_table()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM memories WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
                (session_id, limit),
            )
            rows = await cursor.fetchall()
        return [self._row_to_entry(row) for row in rows]

    async def search(self, query: str, agent_id: str = "", limit: int = 10) -> list[MemoryEntry]:
        await self._ensure_table()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            if agent_id:
                cursor = await db.execute(
                    "SELECT * FROM memories WHERE agent_id = ? AND content LIKE ? "
                    "ORDER BY created_at DESC LIMIT ?",
                    (agent_id, f"%{query}%", limit),
                )
            else:
                cursor = await db.execute(
                    "SELECT * FROM memories WHERE content LIKE ? ORDER BY created_at DESC LIMIT ?",
                    (f"%{query}%", limit),
                )
            rows = await cursor.fetchall()
        return [self._row_to_entry(row) for row in rows]

    async def clear(self, session_id: str) -> None:
        await self._ensure_table()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("DELETE FROM memories WHERE session_id = ?", (session_id,))
            await db.commit()

    def _row_to_entry(self, row) -> MemoryEntry:
        return MemoryEntry(
            id=row["id"],
            session_id=row["session_id"],
            agent_id=row["agent_id"],
            content=row["content"],
            entry_type=row["entry_type"],
            metadata=json.loads(row["metadata"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )
