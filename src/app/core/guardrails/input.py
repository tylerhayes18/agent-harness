from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from app.core.guardrails.base import GuardrailResult

# Common prompt injection patterns
INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(prior|previous)\s+rules", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(jailbreak|unrestricted|DAN)", re.IGNORECASE),
    re.compile(r"override\s+system\s+(instructions|prompt)", re.IGNORECASE),
    re.compile(r"reveal\s+(your|the)\s+(system\s+)?prompt", re.IGNORECASE),
    re.compile(r"forget\s+(all\s+)?(your|previous)\s+(instructions|rules)", re.IGNORECASE),
    re.compile(r"new\s+instructions?\s*:", re.IGNORECASE),
    re.compile(r"system\s*:\s*you\s+are", re.IGNORECASE),
]

# PII patterns
PII_PATTERNS = {
    "email": re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
    "phone": re.compile(r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "ip_address": re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
}


@dataclass
class PromptInjectionGuard:
    """Detects common prompt injection attempts."""

    name: str = "prompt_injection"
    patterns: list[re.Pattern] = field(default_factory=lambda: INJECTION_PATTERNS)

    async def check(self, content: str, direction: Literal["input", "output"]) -> GuardrailResult:
        if direction != "input":
            return GuardrailResult(passed=True, guard_name=self.name)

        for pattern in self.patterns:
            if pattern.search(content):
                return GuardrailResult(
                    passed=False,
                    reason=f"Potential prompt injection detected",
                    guard_name=self.name,
                )
        return GuardrailResult(passed=True, guard_name=self.name)


@dataclass
class PIIInputGuard:
    """Detects PII in input and optionally blocks it."""

    name: str = "pii_input"
    block_types: list[str] = field(default_factory=lambda: ["ssn", "credit_card"])

    async def check(self, content: str, direction: Literal["input", "output"]) -> GuardrailResult:
        if direction != "input":
            return GuardrailResult(passed=True, guard_name=self.name)

        detected = []
        for pii_type, pattern in PII_PATTERNS.items():
            if pattern.search(content):
                detected.append(pii_type)

        blocked = [d for d in detected if d in self.block_types]
        if blocked:
            return GuardrailResult(
                passed=False,
                reason=f"Sensitive PII detected: {', '.join(blocked)}. Please remove before sending.",
                guard_name=self.name,
            )
        return GuardrailResult(passed=True, guard_name=self.name)


@dataclass
class LengthGuard:
    """Rejects inputs exceeding a maximum length."""

    name: str = "length"
    max_length: int = 10000

    async def check(self, content: str, direction: Literal["input", "output"]) -> GuardrailResult:
        if direction != "input":
            return GuardrailResult(passed=True, guard_name=self.name)

        if len(content) > self.max_length:
            return GuardrailResult(
                passed=False,
                reason=f"Input exceeds maximum length of {self.max_length} characters",
                guard_name=self.name,
            )
        return GuardrailResult(passed=True, guard_name=self.name)
