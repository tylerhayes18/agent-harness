from __future__ import annotations

from typing import AsyncIterator, Protocol

from app.core.llm.models import ChatMessage, LLMResponse, ToolSchema


class LLMProvider(Protocol):
    async def complete(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        tools: list[ToolSchema] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        stop: list[str] | None = None,
    ) -> LLMResponse: ...

    async def stream(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        tools: list[ToolSchema] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]: ...


def create_llm_provider(**kwargs) -> LLMProvider:
    from app.core.llm.litellm_provider import LiteLLMProvider
    return LiteLLMProvider(**kwargs)
