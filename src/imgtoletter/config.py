"""Application settings loaded from environment variables."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration (12-factor, prefix ``IMGTOLETTER_``)."""

    model_config = SettingsConfigDict(env_prefix="IMGTOLETTER_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://imgtoletter:imgtoletter@localhost:5432/imgtoletter"
    model_dir: Path = Path("models")
    data_dir: Path = Path("data")
    max_upload_bytes: int = 10_485_760  # phone photos are several MB
    max_image_pixels: int = 50_000_000
    confidence_threshold: float = 0.5
    log_level: str = "INFO"
    history_enabled: bool = False
    otel_enabled: bool = False
