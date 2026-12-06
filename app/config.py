"""Runtime settings, read from environment variables or a .env file."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = ""  # "fake" | "gemini" | "" (auto)
    gemini_api_key: str = ""
    gemini_chat_model: str = "gemini-3.5-flash-lite"
    gemini_embed_model: str = "gemini-embedding-001"
    # Seconds to wait between Gemini calls. The free tier limits calls per minute.
    gemini_min_interval: float = 0.0

    database_url: str = ""  # empty -> file store (see store_path)
    # Where uploads are kept when no database is set. Empty -> memory only.
    store_path: str = "data/store.json"

    embed_dim: int = 768
    chunk_words: int = 45
    chunk_overlap: int = 10
    top_k: int = 3
    max_retries: int = 1  # extra retrieve/grade rounds for weak requirements

    # A requirement counts as "met" at or above this grade, "partial" above half of it.
    met_threshold: float = 0.6
    nice_weight: float = 0.4  # weight of nice-to-have requirements (must-have = 1.0)

    @property
    def provider(self) -> str:
        if self.llm_provider:
            return self.llm_provider.lower()
        return "gemini" if self.gemini_api_key else "fake"


@lru_cache
def get_settings() -> Settings:
    return Settings()
