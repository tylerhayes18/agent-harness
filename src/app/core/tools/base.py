from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable, get_type_hints

from app.core.llm.models import ToolSchema


# Python type -> JSON Schema type mapping
_TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _python_type_to_json_schema(tp: type) -> dict[str, Any]:
    """Convert a Python type hint to a JSON Schema type."""
    origin = getattr(tp, "__origin__", None)
    if origin is list:
        args = getattr(tp, "__args__", (Any,))
        return {"type": "array", "items": _python_type_to_json_schema(args[0]) if args else {}}
    if origin is dict:
        return {"type": "object"}
    return {"type": _TYPE_MAP.get(tp, "string")}


def _extract_parameters(fn: Callable) -> dict[str, Any]:
    """Extract JSON Schema parameters from function type hints."""
    hints = get_type_hints(fn)
    sig = inspect.signature(fn)
    properties: dict[str, Any] = {}
    required: list[str] = []

    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        tp = hints.get(name, str)
        prop = _python_type_to_json_schema(tp)

        # Use docstring-style description if available via annotation
        if param.default is inspect.Parameter.empty:
            required.append(name)
        else:
            prop["default"] = param.default

        properties[name] = prop

    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


@dataclass
class Tool:
    """A callable tool that can be bound to an LLM."""
    name: str
    description: str
    fn: Callable[..., Awaitable[str]]
    parameters: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    def to_schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
        )


def tool(
    name: str | None = None,
    description: str | None = None,
    tags: list[str] | None = None,
) -> Callable:
    """Decorator that converts an async function into a Tool."""

    def decorator(fn: Callable[..., Awaitable[str]]) -> Tool:
        tool_name = name or fn.__name__
        tool_desc = description or fn.__doc__ or f"Tool: {tool_name}"
        return Tool(
            name=tool_name,
            description=tool_desc.strip(),
            fn=fn,
            parameters=_extract_parameters(fn),
            tags=tags or [],
        )

    return decorator
