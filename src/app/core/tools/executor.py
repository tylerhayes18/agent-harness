from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from app.core.common.errors import ToolExecutionError, ToolTimeoutError
from app.core.common.logging import get_logger
from app.core.tools.base import Tool

log = get_logger(__name__)


@dataclass
class ToolResult:
    tool_name: str
    output: str
    error: str | None = None
    duration_ms: float = 0
    truncated: bool = False


class ToolExecutor:
    """Executes tools safely with timeout, error handling, and output truncation."""

    def __init__(
        self,
        timeout_seconds: float = 30.0,
        max_output_length: int = 8000,
    ):
        self.timeout_seconds = timeout_seconds
        self.max_output_length = max_output_length

    async def execute(self, tool: Tool, arguments: dict) -> ToolResult:
        start = time.monotonic()
        try:
            result = await asyncio.wait_for(
                tool.fn(**arguments),
                timeout=self.timeout_seconds,
            )
            duration_ms = (time.monotonic() - start) * 1000
            output = str(result)
            truncated = False

            if len(output) > self.max_output_length:
                output = output[: self.max_output_length] + "\n... [truncated]"
                truncated = True

            log.info(
                "tool_executed",
                tool=tool.name,
                duration_ms=round(duration_ms, 1),
                truncated=truncated,
            )
            return ToolResult(
                tool_name=tool.name,
                output=output,
                duration_ms=duration_ms,
                truncated=truncated,
            )
        except asyncio.TimeoutError:
            duration_ms = (time.monotonic() - start) * 1000
            log.warning("tool_timeout", tool=tool.name, timeout=self.timeout_seconds)
            return ToolResult(
                tool_name=tool.name,
                output="",
                error=f"Tool '{tool.name}' timed out after {self.timeout_seconds}s",
                duration_ms=duration_ms,
            )
        except Exception as e:
            duration_ms = (time.monotonic() - start) * 1000
            log.error("tool_error", tool=tool.name, error=str(e))
            return ToolResult(
                tool_name=tool.name,
                output="",
                error=f"Tool '{tool.name}' failed: {e}",
                duration_ms=duration_ms,
            )
