"""
Centralized configuration for Dataset Builder Agent.
All values are driven by environment variables or .env file.
No hardcoded secrets.
"""
from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

# Always resolve .env relative to THIS file, not the working directory
_ENV_FILE = Path(__file__).parent / ".env"
load_dotenv(_ENV_FILE, override=False)


class GroqSettings(BaseSettings):
    api_key: str = Field(..., alias="GROQ_API_KEY")
    model: str = Field(default="llama-3.3-70b-versatile", alias="GROQ_MODEL")
    temperature: float = Field(default=0.1, alias="GROQ_TEMPERATURE")
    max_tokens: int = Field(default=4096, alias="GROQ_MAX_TOKENS")

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


class MinIOSettings(BaseSettings):
    endpoint: str = Field(default="localhost:9000", alias="MINIO_ENDPOINT")
    access_key: str = Field(default="minioadmin", alias="MINIO_ACCESS_KEY")
    secret_key: str = Field(default="minioadmin", alias="MINIO_SECRET_KEY")
    secure: bool = Field(default=False, alias="MINIO_SECURE")
    bucket: str = Field(default="datasets", alias="MINIO_BUCKET")

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


class PostgresSettings(BaseSettings):
    host: str = Field(default="localhost", alias="POSTGRES_HOST")
    port: int = Field(default=5432, alias="POSTGRES_PORT")
    user: str = Field(default="postgres", alias="POSTGRES_USER")
    password: str = Field(default="postgres", alias="POSTGRES_PASSWORD")
    db: str = Field(default="dataset_agent", alias="POSTGRES_DB")

    @property
    def url(self) -> str:
        return f"postgresql+asyncpg://{self.user}:{self.password}@{self.host}:{self.port}/{self.db}"

    @property
    def sync_url(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.db}"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


class QdrantSettings(BaseSettings):
    host: str = Field(default="localhost", alias="QDRANT_HOST")
    port: int = Field(default=6333, alias="QDRANT_PORT")
    collection_images: str = Field(default="image_embeddings", alias="QDRANT_COLLECTION")

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


class RedisSettings(BaseSettings):
    host: str = Field(default="localhost", alias="REDIS_HOST")
    port: int = Field(default=6379, alias="REDIS_PORT")
    db: int = Field(default=0, alias="REDIS_DB")

    @property
    def url(self) -> str:
        return f"redis://{self.host}:{self.port}/{self.db}"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


class AppSettings(BaseSettings):
    app_name: str = Field(default="Dataset Builder Agent", alias="APP_NAME")
    debug: bool = Field(default=False, alias="DEBUG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Validation thresholds
    siglip_threshold: float = Field(default=0.25, alias="SIGLIP_THRESHOLD")
    blur_threshold: float = Field(default=100.0, alias="BLUR_THRESHOLD")
    min_resolution: int = Field(default=224, alias="MIN_RESOLUTION")

    # Deduplication
    phash_threshold: int = Field(default=8, alias="PHASH_THRESHOLD")
    clip_similarity_threshold: float = Field(default=0.95, alias="CLIP_SIMILARITY_THRESHOLD")

    # Source whitelist
    allowed_sources: list[str] = Field(
        default=["open_images", "roboflow", "huggingface", "flickr", "kaggle", "wikimedia"],
        alias="ALLOWED_SOURCES",
    )

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


class Settings(BaseSettings):
    groq: GroqSettings = Field(default_factory=GroqSettings)
    minio: MinIOSettings = Field(default_factory=MinIOSettings)
    postgres: PostgresSettings = Field(default_factory=PostgresSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    app: AppSettings = Field(default_factory=AppSettings)

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache()
def get_settings() -> Settings:
    """Cached singleton settings instance."""
    return Settings()
