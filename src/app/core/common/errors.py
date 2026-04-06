class HarnessError(Exception):
    """Base exception for all harness errors."""


class LLMError(HarnessError):
    """Error during LLM invocation."""


class LLMRateLimitError(LLMError):
    """Rate limit hit on LLM provider."""


class ToolExecutionError(HarnessError):
    """Error during tool execution."""


class ToolTimeoutError(ToolExecutionError):
    """Tool execution timed out."""


class ToolValidationError(ToolExecutionError):
    """Tool arguments failed validation."""


class GuardrailBlockedError(HarnessError):
    """Input or output blocked by guardrail."""

    def __init__(self, reason: str, guard_name: str = ""):
        self.reason = reason
        self.guard_name = guard_name
        super().__init__(f"Blocked by {guard_name}: {reason}" if guard_name else reason)


class AgentError(HarnessError):
    """Error during agent execution."""


class AgentMaxStepsError(AgentError):
    """Agent hit maximum step limit."""


class CheckpointError(HarnessError):
    """Error during checkpoint save/load."""


class MemoryError(HarnessError):
    """Error during memory operations."""
