from __future__ import annotations

from datetime import datetime

from app.core.llm.models import ChatMessage
from app.core.memory.models import MemoryEntry


class ContextManager:
    """Assembles the full context (system prompt + memory + tools) for an agent invocation."""

    def build_system_prompt(
        self,
        base_prompt: str,
        agent_name: str = "",
        long_term_memories: list[MemoryEntry] | None = None,
    ) -> str:
        parts = [base_prompt]

        if long_term_memories:
            memory_text = "\n".join(f"- {m.content}" for m in long_term_memories)
            parts.append(f"\n## Known context about this user:\n{memory_text}")

        parts.append(f"\nCurrent date and time: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}")

        return "\n".join(parts)

    def build_messages(
        self,
        system_prompt: str,
        user_input: str,
        history: list[ChatMessage] | None = None,
    ) -> list[ChatMessage]:
        messages = [ChatMessage.system(system_prompt)]
        if history:
            messages.extend(history)
        messages.append(ChatMessage.user(user_input))
        return messages
