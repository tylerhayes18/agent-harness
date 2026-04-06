from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class MemoryEntry(BaseModel):
    """A single memory item (fact, preference, or summary)."""
    id: str = ""
    session_id: str = ""
    agent_id: str = ""
    content: str = ""
    entry_type: str = "fact"  # fact, summary, preference
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class ConversationTurn(BaseModel):
    """A single turn in a conversation (user input + assistant response)."""
    role: str
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
