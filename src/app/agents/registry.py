from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.agents.base import BaseAgent


@dataclass
class AgentInfo:
    agent_id: str
    description: str
    default_model: str | None


class AgentRegistry:
    """Registry for agent classes. Agents register themselves via @register_agent."""

    _instance: AgentRegistry | None = None
    _agents: dict[str, type[BaseAgent]] = {}

    @classmethod
    def get_instance(cls) -> AgentRegistry:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def register(self, agent_cls: type[BaseAgent]) -> None:
        agent_id = agent_cls.agent_id
        if not agent_id:
            raise ValueError(f"Agent class {agent_cls.__name__} must define agent_id")
        self._agents[agent_id] = agent_cls

    def get(self, agent_id: str) -> type[BaseAgent]:
        if agent_id not in self._agents:
            available = ", ".join(self._agents.keys()) or "(none)"
            raise KeyError(f"Unknown agent: {agent_id}. Available: {available}")
        return self._agents[agent_id]

    def list_agents(self) -> list[AgentInfo]:
        return [
            AgentInfo(
                agent_id=cls.agent_id,
                description=cls.description,
                default_model=cls.default_model,
            )
            for cls in self._agents.values()
        ]

    def has(self, agent_id: str) -> bool:
        return agent_id in self._agents


def register_agent(cls: type[BaseAgent]) -> type[BaseAgent]:
    """Decorator to auto-register an agent class."""
    AgentRegistry.get_instance().register(cls)
    return cls
