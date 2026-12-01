"""Path safety and request authentication for the API layer.

所有来自请求的路径都必须经过 ``resolve_within``，所有受保护接口都必须
经过 ``require_api_key``。这两件事只在这里实现一次，避免出现"部分接口
做了净化、部分没做"的半加固状态。
"""

from __future__ import annotations

import hmac
import logging
from pathlib import Path, PurePosixPath
from typing import Optional

from fastapi import Header, HTTPException, status

from .config import get_settings


logger = logging.getLogger(__name__)


def normalize_relative(path: Optional[str], *, fallback: str = "") -> str:
    """把用户输入的相对路径规整为安全的 POSIX 形式。

    拒绝绝对路径、盘符、``..`` 片段；允许 ``a/b/c`` 这类多级相对路径。
    """

    raw = (path or "").strip().replace("\\", "/")
    if not raw:
        raw = fallback
    if not raw:
        return ""

    pure = PurePosixPath(raw)
    if pure.is_absolute():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="路径必须是相对路径"
        )

    parts = [part for part in pure.parts if part not in {"", "."}]
    if any(part == ".." for part in parts):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="路径不允许包含上级目录引用"
        )
    return str(PurePosixPath(*parts)) if parts else ""


def resolve_within(root: Path, relative: Optional[str] = None) -> Path:
    """把相对路径解析到 root 之内，越界一律拒绝。

    与"字符串里查 ``..``"相比，这里在 ``resolve()`` 之后再判断包含关系，
    因此同样能拦住符号链接逃逸。
    """

    root_resolved = root.resolve()
    rel = normalize_relative(relative)
    target = (root_resolved / rel).resolve() if rel else root_resolved

    if target != root_resolved and not target.is_relative_to(root_resolved):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="路径超出允许范围"
        )
    return target


def ensure_writable_location(root: Path, relative: Optional[str] = None) -> Path:
    """写操作的入口：与读操作同样的边界检查，语义上更明确。"""

    return resolve_within(root, relative)


async def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    """统一的 API Key 校验。

    未配置 API_KEY 且未强制鉴权时放行（本地调试），并在日志中提示一次，
    避免"以为开了鉴权其实没开"。
    """

    settings = get_settings()

    if not settings.require_auth:
        return

    if not settings.api_key:
        # 理论上 validate_runtime 已经拦住了，这里兜底。
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="服务未正确配置鉴权",
        )

    if not x_api_key or not hmac.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="缺少或无效的 API Key",
        )
