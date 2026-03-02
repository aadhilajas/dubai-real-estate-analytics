"""
backend/config.py
-----------------
Application settings loaded from environment variables via pydantic-settings.

All configuration is centralised here. Modules import from this file —
no os.getenv() calls scattered across the codebase.

Environment variables can be:
  - Set in the shell before launching uvicorn
  - Placed in a .env file in the project root (loaded automatically)
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application configuration.

    All fields can be overridden via environment variables (case-insensitive).
    E.g. ``DATABASE_URL=postgresql+asyncpg://...`` or a ``.env`` file.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ────────────────────────────────────────────────────────
    APP_NAME:    str = "Dubai Real Estate Analytics API"
    APP_VERSION: str = "1.0.0"
    DEBUG:       bool = False

    # ── API ────────────────────────────────────────────────────────────────
    API_V1_PREFIX: str = "/api/v1"
    HOST:          str = "0.0.0.0"
    PORT:          int = 8000

    # ── CORS ───────────────────────────────────────────────────────────────
    # Comma-separated list of allowed origins
    CORS_ORIGINS: str = "http://localhost:8501,http://localhost:3000"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    # ── Database ───────────────────────────────────────────────────────────
    DATABASE_URL: str = Field(
        default="sqlite+aiosqlite:///./dubai_realestate.db",
        description="Database connection string",
    )
    DB_ECHO:        bool  = False   # Log SQL queries (useful for debugging)
    DB_POOL_SIZE:   int   = 10
    DB_MAX_OVERFLOW:int   = 20
    DB_POOL_TIMEOUT:float = 30.0

    @field_validator("DATABASE_URL")
    @classmethod
    def must_be_asyncpg(cls, v: str) -> str:
        if "asyncpg" not in v and "sqlite" not in v:
            # Auto-convert psycopg2 URLs to asyncpg
            v = v.replace("postgresql://", "postgresql+asyncpg://")
            v = v.replace("postgres://",   "postgresql+asyncpg://")
        return v

    # ── ML Model paths ─────────────────────────────────────────────────────
    PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

    @property
    def model_path(self) -> Path:
        return self.PROJECT_ROOT / "models" / "best_price_model.pkl"

    @property
    def preprocessor_path(self) -> Path:
        return self.PROJECT_ROOT / "models" / "preprocessor.pkl"

    # ── Logging ────────────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"

    # ── Prediction caching ─────────────────────────────────────────────────
    # If True, cache predictions per feature-set hash (avoids duplicate inference)
    ENABLE_PREDICTION_CACHE: bool = True

    # ── Analytics ─────────────────────────────────────────────────────────
    ANALYTICS_CACHE_TTL_SECONDS: int = 3600  # 1 hour


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return the cached Settings singleton.

    Using ``@lru_cache`` ensures the ``.env`` file is read only once per
    process lifetime, not on every request.
    """
    return Settings()
