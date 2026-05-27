"""Application configuration for the API service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    app_name: str
    host: str
    port: int
    data_dir: Path
    database_path: Path
    local_knowledge_dir: Path
    knowledge_root: Path
    default_knowledge_base_id: str
    minio_cache_dir: Path
    minio_endpoint: Optional[str]
    minio_access_key: Optional[str]
    minio_secret_key: Optional[str]
    minio_secure: bool


def get_settings() -> Settings:
    data_dir = Path(os.getenv("API_DATA_DIR", PROJECT_ROOT / "data")).expanduser()

    return Settings(
        app_name=os.getenv("API_APP_NAME", "Knowledge QA API"),
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
        data_dir=data_dir,
        database_path=Path(
            os.getenv("API_DATABASE_PATH", data_dir / "app.sqlite3")
        ).expanduser(),
        local_knowledge_dir=Path(
            os.getenv("API_LOCAL_KNOWLEDGE_DIR", data_dir / "knowledge")
        ).expanduser(),
        knowledge_root=Path(
            os.getenv("API_DEFAULT_KNOWLEDGE_PATH", PROJECT_ROOT / "knowledge")
        ).expanduser(),
        default_knowledge_base_id=os.getenv("API_DEFAULT_KNOWLEDGE_BASE_ID", "default"),
        minio_cache_dir=Path(
            os.getenv("API_MINIO_CACHE_DIR", data_dir / "minio_cache")
        ).expanduser(),
        minio_endpoint=os.getenv("MINIO_ENDPOINT"),
        minio_access_key=os.getenv("MINIO_ACCESS_KEY"),
        minio_secret_key=os.getenv("MINIO_SECRET_KEY"),
        minio_secure=_bool_env("MINIO_SECURE", False),
    )
