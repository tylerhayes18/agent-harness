from __future__ import annotations

from typing import Literal

from app.core.common.errors import GuardrailBlockedError
from app.core.common.logging import get_logger
from app.core.guardrails.base import Guardrail, GuardrailResult

log = get_logger(__name__)


class GuardrailPipeline:
    """
    Chains multiple guardrails together.

    Input: short-circuits on first block.
    Output: runs all guards, applies modifications (e.g. PII redaction), blocks if any guard fails.
    """

    def __init__(self, guards: list[Guardrail] | None = None):
        self.guards: list[Guardrail] = guards or []

    def add(self, guard: Guardrail) -> None:
        self.guards.append(guard)

    async def run_input(self, content: str) -> str:
        """Run input guardrails. Returns content if passed, raises GuardrailBlockedError if blocked."""
        for guard in self.guards:
            result = await guard.check(content, "input")
            if not result.passed:
                log.warning(
                    "input_blocked",
                    guard=result.guard_name,
                    reason=result.reason,
                )
                raise GuardrailBlockedError(
                    reason=result.reason or "Blocked",
                    guard_name=result.guard_name,
                )
        return content

    async def run_output(self, content: str) -> str:
        """
        Run output guardrails. Returns (possibly modified) content.
        Raises GuardrailBlockedError if output is blocked.
        """
        modified = content
        for guard in self.guards:
            result = await guard.check(modified, "output")
            if not result.passed:
                log.warning(
                    "output_blocked",
                    guard=result.guard_name,
                    reason=result.reason,
                )
                raise GuardrailBlockedError(
                    reason=result.reason or "Blocked",
                    guard_name=result.guard_name,
                )
            if result.modified_content is not None:
                modified = result.modified_content
        return modified
