from __future__ import annotations

import json
from typing import Any, AsyncIterator

import litellm

from app.core.common.errors import LLMError, LLMRateLimitError
from app.core.common.logging import get_logger
from app.core.llm.models import (
    ChatMessage,
    LLMResponse,
    TokenUsage,
    ToolCall,
    ToolSchema,
)

log = get_logger(__name__)

# Suppress litellm's verbose logging
litellm.suppress_debug_info = True


class LiteLLMProvider:
    """Multi-provider LLM via litellm. Supports OpenAI-compatible, Anthropic, OpenAI, and more."""

    def __init__(
        self,
        default_model: str = "ollama/gemma4",
        api_base: str | None = None,
        api_key: str | None = None,
        max_retries: int = 3,
    ):
        self.default_model = default_model
        self.api_base = api_base
        self.api_key = api_key
        self.max_retries = max_retries

    def _build_messages(self, messages: list[ChatMessage]) -> list[dict[str, Any]]:
        result = []
        for msg in messages:
            d: dict[str, Any] = {"role": msg.role}
            if msg.content is not None:
                d["content"] = msg.content
            if msg.tool_calls:
                d["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            if msg.tool_call_id:
                d["tool_call_id"] = msg.tool_call_id
            if msg.name:
                d["name"] = msg.name
            result.append(d)
        return result

    def _build_tools(self, tools: list[ToolSchema] | None) -> list[dict[str, Any]] | None:
        if not tools:
            return None
        return [t.to_openai_format() for t in tools]

    def _parse_response(self, response: Any) -> LLMResponse:
        choice = response.choices[0]
        message = choice.message

        tool_calls = []
        if message.tool_calls:
            for tc in message.tool_calls:
                args = tc.function.arguments
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"raw": args}
                tool_calls.append(
                    ToolCall(id=tc.id, name=tc.function.name, arguments=args)
                )

        usage = TokenUsage()
        if response.usage:
            usage = TokenUsage(
                prompt_tokens=response.usage.prompt_tokens or 0,
                completion_tokens=response.usage.completion_tokens or 0,
                total_tokens=response.usage.total_tokens or 0,
            )

        return LLMResponse(
            content=message.content,
            tool_calls=tool_calls,
            usage=usage,
            model=response.model or "",
            finish_reason=choice.finish_reason or "",
        )

    async def complete(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        tools: list[ToolSchema] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        model = model or self.default_model

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": self._build_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "num_retries": self.max_retries,
        }
        if self.api_base:
            kwargs["api_base"] = self.api_base
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if tools:
            kwargs["tools"] = self._build_tools(tools)
        if stop:
            kwargs["stop"] = stop

        try:
            response = await litellm.acompletion(**kwargs)
            result = self._parse_response(response)
            log.info(
                "llm_complete",
                model=model,
                prompt_tokens=result.usage.prompt_tokens,
                completion_tokens=result.usage.completion_tokens,
                has_tool_calls=result.has_tool_calls,
            )
            return result
        except litellm.RateLimitError as e:
            raise LLMRateLimitError(str(e)) from e
        except Exception as e:
            raise LLMError(f"LLM completion failed: {e}") from e

    async def stream(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        tools: list[ToolSchema] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]:
        model = model or self.default_model

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": self._build_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if self.api_base:
            kwargs["api_base"] = self.api_base
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if tools:
            kwargs["tools"] = self._build_tools(tools)

        try:
            response = await litellm.acompletion(**kwargs)
            async for chunk in response:
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content
        except litellm.RateLimitError as e:
            raise LLMRateLimitError(str(e)) from e
        except Exception as e:
            raise LLMError(f"LLM stream failed: {e}") from e
