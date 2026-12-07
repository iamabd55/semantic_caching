from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.pricing import TokenPricing


class Settings(BaseSettings):
    # App Settings
    PROJECT_NAME: str = "Semantic Caching Gateway"
    ENVIRONMENT: str = "development"
    DEBUG: bool = Field(default=False, validation_alias="GATEWAY_DEBUG")

    # LLM API Keys (loaded from .env)
    OPENROUTER_API_KEY: str | None = None
    GROQ_API_KEY: str | None = None
    DEFAULT_PROVIDER: str = "openrouter"
    FALLBACK_PROVIDER: Literal["", "openrouter", "groq"] = ""
    FALLBACK_MODEL_MAP: dict[str, str] = Field(default_factory=dict)
    MODEL_PRICING_USD: dict[str, dict[str, TokenPricing]] = Field(default_factory=dict)

    # Infrastructure URLs & Collections
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_COLLECTION_NAME: str = "semantic_cache"
    REDIS_URL: str = "redis://localhost:6379"

    # Semantic Cache, TTL & Embedding Defaults
    SIMILARITY_THRESHOLD: float = 0.85
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384
    DEFAULT_CACHE_TTL_SECONDS: int = 86400  # 24 hours default

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_fallback(self) -> "Settings":
        if self.FALLBACK_PROVIDER:
            if self.FALLBACK_PROVIDER == self.DEFAULT_PROVIDER.strip().lower():
                raise ValueError("FALLBACK_PROVIDER must differ from DEFAULT_PROVIDER")
            if not self.FALLBACK_MODEL_MAP or any(
                not source.strip() or not destination.strip()
                for source, destination in self.FALLBACK_MODEL_MAP.items()
            ):
                raise ValueError("FALLBACK_MODEL_MAP must map at least one model to a nonempty model ID")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
