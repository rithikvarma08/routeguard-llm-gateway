"""Single source of truth for models, prices, and runtime settings."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class ModelConfig:
    name: str
    input_price_per_million: float
    output_price_per_million: float


# Prices are USD per 1M tokens. Checked 2026-11-22.
# Verify current model IDs and prices at https://console.groq.com/docs/models
MODELS: dict[str, ModelConfig] = {
    "cheap": ModelConfig(
        name="openai/gpt-oss-20b",
        input_price_per_million=0.075,
        output_price_per_million=0.30,
    ),
    "strong": ModelConfig(
        name="openai/gpt-oss-120b",
        input_price_per_million=0.15,
        output_price_per_million=0.60,
    ),
}


def model_config(model_name: str) -> ModelConfig:
    for config in MODELS.values():
        if config.name == model_name:
            return config
    raise ValueError(f"Unknown model: {model_name}")


def tier_for_model(model_name: str) -> str:
    for tier, config in MODELS.items():
        if config.name == model_name:
            return tier
    raise ValueError(f"Unknown model: {model_name}")


def calculate_cost(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """(input_tokens * input_price + output_tokens * output_price) / 1,000,000."""
    config = model_config(model_name)
    return (
        input_tokens * config.input_price_per_million
        + output_tokens * config.output_price_per_million
    ) / 1_000_000


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    database_url: str = "sqlite:///./data/routeguard.db"
    request_timeout_seconds: float = 30.0
    max_retries: int = 2
    retry_base_delay_seconds: float = 0.5
    cache_ttl_seconds: float = 300.0
    cache_max_entries: int = 512

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        return cls(
            groq_api_key=os.getenv("GROQ_API_KEY") or None,
            groq_base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            database_url=os.getenv("DATABASE_URL", "sqlite:///./data/routeguard.db"),
            request_timeout_seconds=float(os.getenv("REQUEST_TIMEOUT_SECONDS", "30")),
            max_retries=int(os.getenv("MAX_RETRIES", "2")),
            retry_base_delay_seconds=float(os.getenv("RETRY_BASE_DELAY_SECONDS", "0.5")),
            cache_ttl_seconds=float(os.getenv("CACHE_TTL_SECONDS", "300")),
            cache_max_entries=int(os.getenv("CACHE_MAX_ENTRIES", "512")),
        )

    def require_groq_key(self) -> str:
        if not self.groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return self.groq_api_key
