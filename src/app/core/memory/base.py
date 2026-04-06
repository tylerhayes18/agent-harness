from __future__ import annotations

from typing import Protocol

from app.core.memory.models import MemoryEntry


class MemoryStore(Protocol):
    """Protocol for long-term memory storage."""

    async def add(self, entry: MemoryEntry) -> str:
        """Store a memory entry. Returns the entry ID."""
        ...

    async def get_recent(self, session_id: str, limit: int = 20) -> list[MemoryEntry]:
        """Get recent memories for a session."""
        ...

    async def search(self, query: str, agent_id: str = "", limit: int = 10) -> list[MemoryEntry]:
        """Search memories by content."""
        ...

    async def clear(self, session_id: str) -> None:
        """Clear all memories for a session."""
        ...
