from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.agents.registry import AgentRegistry
from app.api.v1.deps import get_llm, get_tool_executor, get_tool_registry
from app.core.llm.provider import LLMProvider
from app.core.tools.executor import ToolExecutor
from app.core.tools.registry import ToolRegistry

router = APIRouter(prefix="/agents", tags=["agents"])


class AgentRunRequest(BaseModel):
    input: str
    session_id: str = ""
    config: dict[str, Any] = Field(default_factory=dict)


class AgentRunResponse(BaseModel):
    output: str
    session_id: str
    steps: int = 0
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None


@router.get("")
async def list_agents():
    """List all registered agents."""
    registry = AgentRegistry.get_instance()
    return {
        "agents": [
            {
                "agent_id": info.agent_id,
                "description": info.description,
                "default_model": info.default_model,
            }
            for info in registry.list_agents()
        ]
    }


@router.post("/{agent_id}/run")
async def run_agent(
    agent_id: str,
    request: AgentRunRequest,
    llm: LLMProvider = Depends(get_llm),
    tool_registry: ToolRegistry = Depends(get_tool_registry),
    tool_executor: ToolExecutor = Depends(get_tool_executor),
) -> AgentRunResponse:
    """Run an agent with the given input."""
    registry = AgentRegistry.get_instance()

    if not registry.has(agent_id):
        raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found")

    agent_cls = registry.get(agent_id)
    agent = agent_cls(
        llm=llm,
        tool_registry=tool_registry,
        tool_executor=tool_executor,
    )

    session_id = request.session_id or str(uuid.uuid4())

    try:
        result = await agent.run(
            input=request.input,
            session_id=session_id,
            config=request.config,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return AgentRunResponse(
        output=result.output,
        session_id=session_id,
        steps=result.steps,
        tool_calls=result.tool_calls,
        prompt_tokens=result.usage.prompt_tokens,
        completion_tokens=result.usage.completion_tokens,
        error=result.error,
    )
