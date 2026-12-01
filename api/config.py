"""Application configuration for the API service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 再按项目根目录显式加载一次：无论从哪个目录启动，都能读到项目自己的 .env。
load_dotenv(PROJECT_ROOT / ".env")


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
    index_dir: Path
    local_knowledge_dir: Path
    knowledge_root: Path
    default_knowledge_base_id: str
    api_key: Optional[str]
    require_auth: bool
    allow_no_llm: bool
    minio_cache_dir: Path
    minio_endpoint: Optional[str]
    minio_access_key: Optional[str]
    minio_secret_key: Optional[str]
    minio_secure: bool


def get_settings() -> Settings:
    data_dir = Path(os.getenv("API_DATA_DIR", PROJECT_ROOT / "data")).expanduser()
    api_key = os.getenv("API_KEY") or None

    return Settings(
        app_name=os.getenv("API_APP_NAME", "Knowledge QA API"),
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
        data_dir=data_dir,
        database_path=Path(
            os.getenv("API_DATABASE_PATH", data_dir / "app.sqlite3")
        ).expanduser(),
        # 索引产物不再写回知识库目录，避免与只读挂载冲突。
        index_dir=Path(os.getenv("API_INDEX_DIR", data_dir / "index")).expanduser(),
        local_knowledge_dir=Path(
            os.getenv("API_LOCAL_KNOWLEDGE_DIR", data_dir / "knowledge")
        ).expanduser(),
        knowledge_root=Path(
            os.getenv("API_DEFAULT_KNOWLEDGE_PATH", PROJECT_ROOT / "knowledge")
        ).expanduser(),
        default_knowledge_base_id=os.getenv("API_DEFAULT_KNOWLEDGE_BASE_ID", "default"),
        api_key=api_key,
        require_auth=_bool_env("API_REQUIRE_AUTH", bool(api_key)),
        allow_no_llm=_bool_env("API_ALLOW_NO_LLM", False),
        minio_cache_dir=Path(
            os.getenv("API_MINIO_CACHE_DIR", data_dir / "minio_cache")
        ).expanduser(),
        minio_endpoint=os.getenv("MINIO_ENDPOINT"),
        minio_access_key=os.getenv("MINIO_ACCESS_KEY"),
        minio_secret_key=os.getenv("MINIO_SECRET_KEY"),
        minio_secure=_bool_env("MINIO_SECURE", False),
    )


def validate_runtime(settings: Settings) -> None:
    """Fail fast at startup instead of degrading to a silent default.

    没有 API Key 就不允许对外提供写操作；没有 LLM Key 就无法生成答案。
    两种情况都必须显式报错，而不是让服务带着错误配置继续运行。
    """

    problems: list[str] = []

    if settings.require_auth and not settings.api_key:
        problems.append(
            "API_REQUIRE_AUTH 已开启但未设置 API_KEY；"
            "请设置 API_KEY，或将 API_REQUIRE_AUTH=false 用于本地调试。"
        )

    if not os.getenv("LLM_API_KEY") and not settings.allow_no_llm:
        problems.append(
            "未设置 LLM_API_KEY；服务无法生成答案。"
            "请配置 LLM_API_KEY，或设置 API_ALLOW_NO_LLM=true 以显式允许降级运行。"
        )

    if problems:
        raise RuntimeError("启动配置校验失败：\n- " + "\n- ".join(problems))
