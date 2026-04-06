from __future__ import annotations

from typing import Protocol

from app.core.checkpoint.models import Checkpoint, CheckpointMeta


class CheckpointStore(Protocol):
    async def save(self, checkpoint: Checkpoint) -> str:
        """Save a checkpoint. Returns checkpoint ID."""
        ...

    async def load(self, session_id: str) -> Checkpoint | None:
        """Load the most recent checkpoint for a session."""
        ...

    async def list_checkpoints(self, session_id: str) -> list[CheckpointMeta]:
        """List all checkpoints for a session."""
        ...
