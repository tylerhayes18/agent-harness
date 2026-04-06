from __future__ import annotations

from app.core.common.errors import ToolValidationError
from app.core.llm.models import ToolSchema
from app.core.tools.base import Tool


class ToolRegistry:
    """Discovers, stores, and provides tools for agent use."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def register_many(self, tools: list[Tool]) -> None:
        for t in tools:
            self.register(t)

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise ToolValidationError(f"Unknown tool: {name}")
        return self._tools[name]

    def get_schemas(self) -> list[ToolSchema]:
        return [t.to_schema() for t in self._tools.values()]

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())

    def has(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)
