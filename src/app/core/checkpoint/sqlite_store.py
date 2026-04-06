from __future__ import annotations

import json
import uuid
from datetime import datetime

import aiosqlite

from app.core.checkpoint.models import Checkpoint, CheckpointMeta
from app.core.common.logging import get_logger

log = get_logger(__name__)

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS checkpoints (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    agent_id TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL,
    step_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
"""

CREATE_INDEX = """
CREATE INDEX IF NOT EXISTS idx_checkpoints_session ON checkpoints(session_id, created_at);
"""


class SQLiteCheckpointStore:
    """SQLite-backed checkpoint persistence."""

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

    async def save(self, checkpoint: Checkpoint) -> str:
        await self._ensure_table()
        checkpoint_id = str(uuid.uuid4())
        state_json = json.dumps({
            "messages": checkpoint.messages,
            "metadata": checkpoint.metadata,
        })
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO checkpoints (id, session_id, agent_id, state, step_count, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    checkpoint_id,
                    checkpoint.session_id,
                    checkpoint.agent_id,
                    state_json,
                    checkpoint.step_count,
                    checkpoint.created_at.isoformat(),
                ),
            )
            await db.commit()
        log.info("checkpoint_saved", session_id=checkpoint.session_id, id=checkpoint_id)
        return checkpoint_id

    async def load(self, session_id: str) -> Checkpoint | None:
        await self._ensure_table()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM checkpoints WHERE session_id = ? ORDER BY created_at DESC LIMIT 1",
                (session_id,),
            )
            row = await cursor.fetchone()
        if not row:
            return None
        state = json.loads(row["state"])
        return Checkpoint(
            session_id=row["session_id"],
            agent_id=row["agent_id"],
            messages=state.get("messages", []),
            step_count=row["step_count"],
            metadata=state.get("metadata", {}),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    async def list_checkpoints(self, session_id: str) -> list[CheckpointMeta]:
        await self._ensure_table()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT id, session_id, agent_id, step_count, created_at "
                "FROM checkpoints WHERE session_id = ? ORDER BY created_at DESC",
                (session_id,),
            )
            rows = await cursor.fetchall()
        return [
            CheckpointMeta(
                checkpoint_id=row["id"],
                session_id=row["session_id"],
                agent_id=row["agent_id"],
                step_count=row["step_count"],
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in rows
        ]
