from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class Checkpoint(BaseModel):
    """Full agent state snapshot."""
    session_id: str
    agent_id: str = ""
    messages: list[dict[str, Any]] = Field(default_factory=list)
    step_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class CheckpointMeta(BaseModel):
    """Lightweight checkpoint metadata (for listing)."""
    checkpoint_id: str
    session_id: str
    agent_id: str = ""
    step_count: int = 0
    created_at: datetime = Field(default_factory=datetime.utcnow)
