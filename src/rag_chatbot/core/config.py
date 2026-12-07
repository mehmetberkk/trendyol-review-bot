from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_SCRAPER_BASE_URL = (
    "https://public-mdc.trendyol.com/discovery-web-socialgw-service/api/review/{content_id}"
)


class Settings(BaseSettings):
    """Typed application settings loaded from environment and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    anthropic_api_key: str | None = None
    claude_model: str = "claude-sonnet-4-20250514"
    claude_temperature: float = Field(default=0.1, ge=0.0, le=1.0)

    chroma_persist_dir: str = "chroma_db"
    chroma_collection: str = "trendyol_reviews"
    embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"
    data_dir: str = "data"

    min_relevance_score: float = Field(default=0.35, ge=0.0, le=1.0)
    chunk_max_chars: int = Field(default=400, ge=50)
    chunk_overlap_chars: int = Field(default=60, ge=0)
    ingest_batch_size: int = Field(default=128, ge=1)

    scraper_base_url: str = DEFAULT_SCRAPER_BASE_URL
    scraper_delay_seconds: float = Field(default=1.0, ge=0.0)
    scraper_max_retries: int = Field(default=3, ge=0)
    scraper_timeout_seconds: float = Field(default=15.0, gt=0.0)

    log_level: str = "INFO"


def load_settings() -> Settings:
    """Create a fresh Settings instance from the current environment."""
    return Settings()
