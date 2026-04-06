from __future__ import annotations

from app.core.llm.models import ChatMessage


class ShortTermMemory:
    """
    In-memory sliding window of conversation messages.
    Trims oldest messages when limit reached, always preserving the system prompt.
    """

    def __init__(self, max_turns: int = 50):
        self.max_turns = max_turns
        self._sessions: dict[str, list[ChatMessage]] = {}

    def get_messages(self, session_id: str) -> list[ChatMessage]:
        return self._sessions.get(session_id, [])

    def add_message(self, session_id: str, message: ChatMessage) -> None:
        if session_id not in self._sessions:
            self._sessions[session_id] = []
        self._sessions[session_id].append(message)
        self._trim(session_id)

    def add_exchange(self, session_id: str, user_msg: str, assistant_msg: str) -> None:
        self.add_message(session_id, ChatMessage.user(user_msg))
        self.add_message(session_id, ChatMessage.assistant(assistant_msg))

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def _trim(self, session_id: str) -> None:
        messages = self._sessions[session_id]
        if len(messages) <= self.max_turns:
            return

        # Preserve system prompt if it's the first message
        system_msgs = []
        other_msgs = messages
        if messages and messages[0].role == "system":
            system_msgs = [messages[0]]
            other_msgs = messages[1:]

        # Keep the most recent messages
        keep = self.max_turns - len(system_msgs)
        self._sessions[session_id] = system_msgs + other_msgs[-keep:]
