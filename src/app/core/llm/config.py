from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ModelConfig:
    """Configuration for a specific model."""
    model_id: str
    api_base: str | None = None
    api_key: str | None = None
    temperature: float = 0.7
    max_tokens: int = 4096
    extra: dict[str, Any] = field(default_factory=dict)


class ModelRegistry:
    """Registry of available models and their configurations."""

    def __init__(self) -> None:
        self._models: dict[str, ModelConfig] = {}

    def register(self, name: str, config: ModelConfig) -> None:
        self._models[name] = config

    def get(self, name: str) -> ModelConfig | None:
        return self._models.get(name)

    def list_models(self) -> list[str]:
        return list(self._models.keys())


def create_default_registry() -> ModelRegistry:
    """Create a registry with common model configurations."""
    registry = ModelRegistry()

    # Local Gemma 4 via Ollama
    registry.register("gemma4", ModelConfig(
        model_id="ollama/gemma4",
        api_base="http://localhost:11434",
    ))

    # Anthropic Claude
    registry.register("claude-sonnet", ModelConfig(
        model_id="anthropic/claude-sonnet-4-20250514",
        max_tokens=8192,
    ))

    # OpenAI
    registry.register("gpt-4o", ModelConfig(
        model_id="openai/gpt-4o",
        max_tokens=4096,
    ))

    return registry
