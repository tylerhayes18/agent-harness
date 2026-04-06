from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from app.core.llm.models import ChatMessage, TokenUsage
from app.core.llm.provider import LLMProvider
from app.core.tools.registry import ToolRegistry
from app.core.tools.executor import ToolExecutor


class AgentResult(BaseModel):
    """Result from an agent run."""
    output: str
    session_id: str = ""
    steps: int = 0
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    error: str | None = None


class AgentState(BaseModel):
    """Mutable state passed through an agent's execution."""
    messages: list[ChatMessage] = Field(default_factory=list)
    step_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaseAgent(ABC):
    """Abstract base for all agents. Subclass and implement run()."""

    agent_id: str = ""
    description: str = ""
    default_model: str | None = None
    system_prompt: str = "You are a helpful assistant."

    def __init__(
        self,
        llm: LLMProvider,
        tool_registry: ToolRegistry | None = None,
        tool_executor: ToolExecutor | None = None,
    ):
        self.llm = llm
        self.tool_registry = tool_registry or ToolRegistry()
        self.tool_executor = tool_executor or ToolExecutor()

    @abstractmethod
    async def run(
        self,
        input: str,
        session_id: str = "",
        messages: list[ChatMessage] | None = None,
        config: dict[str, Any] | None = None,
    ) -> AgentResult:
        """Execute the agent on the given input."""
        ...

    def _build_initial_messages(
        self,
        input: str,
        system_prompt: str | None = None,
        history: list[ChatMessage] | None = None,
    ) -> list[ChatMessage]:
        """Build the initial message list with system prompt, history, and user input."""
        messages: list[ChatMessage] = []
        messages.append(ChatMessage.system(system_prompt or self.system_prompt))
        if history:
            messages.extend(history)
        messages.append(ChatMessage.user(input))
        return messages
