import os
from typing import List, Union, Optional
from pydantic import AnyHttpUrl, BeforeValidator, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing_extensions import Annotated


def parse_cors_origins(v: Union[str, List[str]]) -> List[str]:
    if isinstance(v, str) and not v.startswith("["):
        return [i.strip() for i in v.split(",")]
    elif isinstance(v, (list, str)):
        return v
    raise ValueError(v)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", "../.env", "../backend/.env", "backend/.env"],
        env_ignore_empty=True,
        extra="ignore",
    )

    # General App Config
    APP_NAME: str = "AI Video Summarizer Backend"
    APP_ENV: str = "development"
    DEBUG: bool = True
    API_V1_STR: str = "/api/v1"
    SECRET_KEY: str = "YOUR_SUPER_SECRET_KEY_MIN_32_CHARS_GOES_HERE"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 11520  # 8 days

    # CORS
    BACKEND_CORS_ORIGINS: Annotated[
        List[str], BeforeValidator(parse_cors_origins)
    ] = ["*"]

    # PostgreSQL Connection
    DATABASE_URL: Optional[str] = None
    POSTGRES_SERVER: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "password"
    POSTGRES_DB: str = "lecture_summarizer"
    POSTGRES_SSLMODE: Optional[str] = None

    @property
    def sqlalchemy_database_uri(self) -> str:
        # If POSTGRES_SERVER is customized (not default localhost), use it
        if self.POSTGRES_SERVER and self.POSTGRES_SERVER != "localhost":
            uri = f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_SERVER}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
            sslmode = self.POSTGRES_SSLMODE or "require"
            return f"{uri}?sslmode={sslmode}"

        if self.DATABASE_URL:
            url = self.DATABASE_URL
            if url.startswith("postgres://"):
                url = "postgresql://" + url[len("postgres://"):]
            elif url.startswith("postgresql+asyncpg://"):
                url = "postgresql://" + url[len("postgresql+asyncpg://"):]
            return url

        uri = f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_SERVER}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        if self.POSTGRES_SSLMODE:
            uri += f"?sslmode={self.POSTGRES_SSLMODE}"
        return uri

    # Cloudflare R2 / S3 Storage
    CF_R2_ACCOUNT_ID: str = ""
    CF_R2_ACCESS_KEY_ID: str = ""
    CF_R2_SECRET_ACCESS_KEY: str = ""
    CF_R2_BUCKET_NAME: str = "lecture-summarizer-assets"
    CF_R2_PUBLIC_URL: str = "https://pub-your-bucket-id.r2.dev"

    # Groq API
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.3-70b-versatile"

    # OpenRouter API
    OPENROUTER_API_KEY: str = ""
    OPENROUTER_MODEL: str = "meta-llama/llama-3.3-70b-instruct"
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    LLM_PROVIDER: str = "openrouter"  # "openrouter", "groq", or "auto"

    # ChromaDB
    CHROMADB_HOST: str = "localhost"
    CHROMADB_PORT: Optional[int] = 8000
    CHROMADB_SSL: bool = False
    CHROMADB_API_KEY: str = ""
    CHROMADB_TENANT: str = "default_tenant"
    CHROMADB_DATABASE: str = "default_database"
    CHROMADB_COLLECTION_NAME: str = "lecture_transcript_embeddings"
    # Empty uses <repo>/cache/chroma so the API and worker share one on-disk index.
    CHROMADB_PERSIST_DIR: str = ""

    # Celery & Redis
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/1"
    # True when a Celery worker consumes the 'celery' queue (Docker setups). False: videos always go
    # to the GPU queue (Colab), and the backend itself downloads YouTube videos and builds Q&A indexes.
    CPU_WORKER_ENABLED: bool = False

    # Backup Default Video Standards (Actual standards loaded from DB)
    DEFAULT_MAX_DURATION_SECONDS: int = 3600
    # The website processes English lectures only: speech goes straight to Qwen3-ASR and summaries are
    # written in English by LED. Upload forms and user preferences cannot change it.
    PIPELINE_LANGUAGE: str = "en"
    # Hard ceiling on video length. The admin's max_duration can be lower, never higher: a 57-minute
    # lecture already takes ~20 minutes and most of a Colab GPU's memory to process.
    MAX_DURATION_CEILING_SECONDS: int = 3600
    DEFAULT_ALLOWED_FORMATS: str = "mp4,avi,mkv"
    DEFAULT_MAX_FILE_SIZE_MB: int = 500


settings = Settings()
