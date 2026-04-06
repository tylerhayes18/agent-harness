from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass
class GuardrailResult:
    """Result from a guardrail check."""
    passed: bool
    modified_content: str | None = None
    reason: str | None = None
    guard_name: str = ""


class Guardrail(Protocol):
    """Protocol for input/output guardrails."""

    name: str

    async def check(
        self,
        content: str,
        direction: Literal["input", "output"],
    ) -> GuardrailResult:
        """Check content and return result. May modify content (for output redaction)."""
        ...
