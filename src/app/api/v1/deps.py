"""FastAPI dependency injection for shared infrastructure."""
from __future__ import annotations

from functools import lru_cache

from app.config import settings
from app.core.llm.litellm_provider import LiteLLMProvider
from app.core.llm.provider import LLMProvider
from app.core.tools.base import Tool
from app.core.tools.executor import ToolExecutor
from app.core.tools.registry import ToolRegistry
from app.core.tools.builtin.web_search import web_search


@lru_cache
def get_llm() -> LLMProvider:
    return LiteLLMProvider(
        default_model=settings.default_model,
        api_base=settings.local_api_base if "ollama" in settings.default_model else None,
    )


@lru_cache
def get_tool_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(web_search)
    return registry


@lru_cache
def get_tool_executor() -> ToolExecutor:
    return ToolExecutor()
