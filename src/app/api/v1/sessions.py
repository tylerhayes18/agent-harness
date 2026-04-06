from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.agents.registry import AgentRegistry
from app.api.v1.deps import get_llm, get_tool_executor, get_tool_registry
from app.core.llm.models import ChatMessage
from app.core.llm.provider import LLMProvider
from app.core.tools.executor import ToolExecutor
from app.core.tools.registry import ToolRegistry

router = APIRouter(prefix="/sessions", tags=["sessions"])

# In-memory session store (replaced by checkpoint store in Phase 4)
_sessions: dict[str, list[ChatMessage]] = {}


class SessionMessageRequest(BaseModel):
    input: str
    agent_id: str = "chatbot"
    config: dict[str, Any] = Field(default_factory=dict)


class SessionMessageResponse(BaseModel):
    output: str
    session_id: str
    steps: int = 0


@router.post("")
async def create_session():
    """Create a new conversation session."""
    session_id = str(uuid.uuid4())
    _sessions[session_id] = []
    return {"session_id": session_id}


@router.get("/{session_id}")
async def get_session(session_id: str):
    """Get session history."""
    if session_id not in _sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "session_id": session_id,
        "message_count": len(_sessions[session_id]),
        "messages": [
            {"role": m.role, "content": m.content}
            for m in _sessions[session_id]
        ],
    }


@router.post("/{session_id}/message")
async def send_message(
    session_id: str,
    request: SessionMessageRequest,
    llm: LLMProvider = Depends(get_llm),
    tool_registry: ToolRegistry = Depends(get_tool_registry),
    tool_executor: ToolExecutor = Depends(get_tool_executor),
) -> SessionMessageResponse:
    """Send a message in an existing session (multi-turn conversation)."""
    if session_id not in _sessions:
        _sessions[session_id] = []

    registry = AgentRegistry.get_instance()
    if not registry.has(request.agent_id):
        raise HTTPException(status_code=404, detail=f"Agent '{request.agent_id}' not found")

    agent_cls = registry.get(request.agent_id)
    agent = agent_cls(
        llm=llm,
        tool_registry=tool_registry,
        tool_executor=tool_executor,
    )

    # Pass conversation history to agent
    history = _sessions[session_id]
    result = await agent.run(
        input=request.input,
        session_id=session_id,
        messages=history,
        config=request.config,
    )

    # Store the exchange in session history
    _sessions[session_id].append(ChatMessage.user(request.input))
    _sessions[session_id].append(ChatMessage.assistant(result.output))

    return SessionMessageResponse(
        output=result.output,
        session_id=session_id,
        steps=result.steps,
    )
