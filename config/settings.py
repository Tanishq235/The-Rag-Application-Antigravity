"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseModel):
    """Centralized configuration for IntelliQuiz AI."""

    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-2.5-flash")

    chunk_size: int = Field(default=800, ge=200, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)
    retrieval_top_k: int = Field(default=10, ge=5, le=30)

    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    chroma_persist_dir: str = Field(default=str(BASE_DIR / "data" / "chroma_db"))

    max_file_size_mb: int = Field(default=20, ge=1, le=100)
    max_generation_attempts: int = Field(default=3, ge=1, le=5)
    llm_timeout_seconds: int = Field(default=45, ge=10, le=180)
    duplicate_similarity_threshold: float = Field(default=0.82, ge=0.5, le=0.98)

    required_question_count: int = Field(default=5)

    @property
    def max_file_size_bytes(self) -> int:
        """Maximum allowed upload size in bytes."""
        return self.max_file_size_mb * 1024 * 1024

    @property
    def chroma_path(self) -> Path:
        """Resolved absolute path for persistent ChromaDB storage."""
        path = Path(self.chroma_persist_dir)
        if not path.is_absolute():
            path = BASE_DIR / path
        return path


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load environment variables from .env and return cached settings."""
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        chunk_size=_env_int("CHUNK_SIZE", 800),
        chunk_overlap=_env_int("CHUNK_OVERLAP", 150),
        retrieval_top_k=_env_int("RETRIEVAL_TOP_K", 10),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip() or "all-MiniLM-L6-v2",
        chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db").strip() or "data/chroma_db",
        max_file_size_mb=_env_int("MAX_FILE_SIZE_MB", 20),
        max_generation_attempts=_env_int("MAX_GENERATION_ATTEMPTS", 3),
        llm_timeout_seconds=_env_int("LLM_TIMEOUT_SECONDS", 45),
        duplicate_similarity_threshold=_env_float("DUPLICATE_SIMILARITY_THRESHOLD", 0.82),
    )
