from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False

    # LLM Providers
    default_model: str = "ollama/gemma4"
    local_api_base: str = "http://localhost:11434"
    anthropic_api_key: str = ""
    openai_api_key: str = ""

    # Memory & Storage
    db_url: str = "sqlite+aiosqlite:///./agent_harness.db"
    short_term_max_turns: int = 50
    long_term_max_results: int = 20

    # Guardrails
    max_input_length: int = 10000
    pii_detection_enabled: bool = True
    safety_check_model: str = ""

    # Checkpointing
    checkpoint_enabled: bool = True

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
