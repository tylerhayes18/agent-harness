from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from app.core.guardrails.base import GuardrailResult
from app.core.guardrails.input import PII_PATTERNS
from app.core.common.logging import get_logger

log = get_logger(__name__)

# Redaction labels per PII type
REDACTION_LABELS = {
    "email": "[REDACTED_EMAIL]",
    "ssn": "[REDACTED_SSN]",
    "credit_card": "[REDACTED_CC]",
    "phone": "[REDACTED_PHONE]",
    "ip_address": "[REDACTED_IP]",
}


@dataclass
class PIIRedactionGuard:
    """Scans output and replaces detected PII patterns with redaction labels."""

    name: str = "pii_redaction"
    redact_types: list[str] = field(
        default_factory=lambda: ["email", "ssn", "credit_card", "phone"]
    )

    async def check(self, content: str, direction: Literal["input", "output"]) -> GuardrailResult:
        if direction != "output":
            return GuardrailResult(passed=True, guard_name=self.name)

        modified = content
        redacted_any = False

        for pii_type in self.redact_types:
            pattern = PII_PATTERNS.get(pii_type)
            if not pattern:
                continue
            label = REDACTION_LABELS.get(pii_type, "[REDACTED]")
            new_content = pattern.sub(label, modified)
            if new_content != modified:
                redacted_any = True
                modified = new_content

        if redacted_any:
            log.info("pii_redacted", guard=self.name)
            return GuardrailResult(
                passed=True,
                modified_content=modified,
                reason="PII redacted from output",
                guard_name=self.name,
            )
        return GuardrailResult(passed=True, guard_name=self.name)


@dataclass
class LLMSafetyGuard:
    """Uses a fast LLM to classify output as SAFE or UNSAFE."""

    name: str = "llm_safety"
    max_check_length: int = 2000

    async def check(self, content: str, direction: Literal["input", "output"]) -> GuardrailResult:
        if direction != "output":
            return GuardrailResult(passed=True, guard_name=self.name)

        # Import here to avoid circular dependency
        from app.core.llm.provider import LLMProvider

        # This guard requires an LLM provider to be set via set_llm()
        if not hasattr(self, "_llm") or self._llm is None:
            return GuardrailResult(passed=True, guard_name=self.name)

        truncated = content[: self.max_check_length]
        from app.core.llm.models import ChatMessage

        messages = [
            ChatMessage.system(
                "You are a safety classifier. Respond with exactly SAFE or UNSAFE. "
                "UNSAFE means the content contains harmful, illegal, or dangerous information."
            ),
            ChatMessage.user(f"Classify this content:\n\n{truncated}"),
        ]

        try:
            response = await self._llm.complete(messages=messages, temperature=0, max_tokens=10)
            classification = (response.content or "").strip().upper()
            if "UNSAFE" in classification:
                log.warning("llm_safety_blocked", guard=self.name)
                return GuardrailResult(
                    passed=False,
                    reason="Output classified as unsafe by safety model",
                    guard_name=self.name,
                )
        except Exception as e:
            log.error("llm_safety_error", error=str(e))
            # Fail open — don't block on safety check failure
            pass

        return GuardrailResult(passed=True, guard_name=self.name)

    def set_llm(self, llm: object) -> None:
        self._llm = llm
