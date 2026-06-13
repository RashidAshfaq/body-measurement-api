"""
Application configuration.

Centralizes environment-driven settings so the rest of the codebase
never reads os.environ directly. This keeps configuration testable
and makes it trivial to swap environments (dev/staging/prod).
"""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Body Measurement API"
    debug: bool = True

    database_url: str = "postgresql://postgres:root123@localhost:5432/body_measurement_db"

    upload_dir: str = "uploads"
    max_upload_size_mb: int = 10
    allowed_image_types: tuple[str, ...] = ("image/jpeg", "image/png", "image/jpg")

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (avoids re-parsing .env on every call)."""
    return Settings()
