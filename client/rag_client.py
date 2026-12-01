"""Python SDK for the knowledge QA API.

服务端接口定义见 ``api/main.py``。这里只做两件事：拼请求、把响应转成
带类型的小对象，不重复实现任何业务逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import httpx


DEFAULT_TIMEOUT = 300.0


@dataclass
class QuestionRecord:
    id: str
    question: str
    answer: str
    status: str
    relevant_files: list[str] = field(default_factory=list)
    created_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_ms: Optional[int] = None
    error: Optional[str] = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "QuestionRecord":
        return cls(
            id=payload.get("id", ""),
            question=payload.get("question", ""),
            answer=payload.get("answer", ""),
            status=payload.get("status", ""),
            relevant_files=payload.get("relevant_files") or [],
            created_at=payload.get("created_at"),
            completed_at=payload.get("completed_at"),
            duration_ms=payload.get("duration_ms"),
            error=payload.get("error"),
        )


@dataclass
class FileNode:
    name: str
    path: str
    is_directory: bool
    size: int = 0
    children: list["FileNode"] = field(default_factory=list)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FileNode":
        return cls(
            name=payload.get("name", ""),
            path=payload.get("path", ""),
            is_directory=bool(payload.get("is_directory")),
            size=int(payload.get("size") or 0),
            children=[cls.from_dict(item) for item in payload.get("children") or []],
        )


class RAGClientError(RuntimeError):
    """接口返回非 2xx 时抛出，附带状态码与原始响应。"""

    def __init__(self, status_code: int, detail: str):
        super().__init__(f"[{status_code}] {detail}")
        self.status_code = status_code
        self.detail = detail


def _raise_for_status(response: httpx.Response) -> None:
    if response.is_success:
        return
    try:
        detail = response.json().get("detail", response.text)
    except Exception:
        detail = response.text
    raise RAGClientError(response.status_code, str(detail))


class RAGClient:
    """同步客户端。作为上下文管理器使用时会自动关闭连接。"""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        api_key: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
    ):
        self.base_url = base_url.rstrip("/")
        headers = {"X-API-Key": api_key} if api_key else {}
        self._client = httpx.Client(base_url=self.base_url, headers=headers, timeout=timeout)

    def __enter__(self) -> "RAGClient":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    # --- health ---

    def health(self) -> dict[str, str]:
        response = self._client.get("/health")
        _raise_for_status(response)
        return response.json()

    # --- questions ---

    def ask(self, question: str) -> QuestionRecord:
        """提问并等待答案（生成阶段是同步的，长问题请把 timeout 调大）。"""

        response = self._client.post("/api/v1/questions", json={"question": question})
        _raise_for_status(response)
        return QuestionRecord.from_dict(response.json())

    def list_questions(self, limit: int = 20, offset: int = 0) -> list[QuestionRecord]:
        response = self._client.get(
            "/api/v1/questions", params={"limit": limit, "offset": offset}
        )
        _raise_for_status(response)
        return [QuestionRecord.from_dict(item) for item in response.json()]

    def get_question(self, record_id: str) -> QuestionRecord:
        response = self._client.get(f"/api/v1/questions/{record_id}")
        _raise_for_status(response)
        return QuestionRecord.from_dict(response.json())

    def delete_question(self, record_id: str) -> None:
        response = self._client.delete(f"/api/v1/questions/{record_id}")
        _raise_for_status(response)

    # --- knowledge files ---

    def list_files(self, path: str = "") -> list[FileNode]:
        response = self._client.get("/api/v1/knowledge/files", params={"path": path})
        _raise_for_status(response)
        return [FileNode.from_dict(item) for item in response.json().get("items", [])]

    def create_folder(self, path: str) -> str:
        response = self._client.post("/api/v1/knowledge/folders", json={"path": path})
        _raise_for_status(response)
        return response.json().get("path", path)

    def upload_file(self, local_path: str, target_path: Optional[str] = None) -> dict[str, Any]:
        with open(local_path, "rb") as handle:
            files = {"file": (local_path.split("/")[-1], handle)}
            data = {"path": target_path} if target_path else {}
            response = self._client.post(
                "/api/v1/knowledge/files", files=files, data=data
            )
        _raise_for_status(response)
        return response.json()

    def download_file(self, path: str, destination: str) -> str:
        response = self._client.get(
            "/api/v1/knowledge/files/download", params={"path": path}
        )
        _raise_for_status(response)
        with open(destination, "wb") as handle:
            handle.write(response.content)
        return destination

    def rename_file(self, old_path: str, new_path: str) -> None:
        response = self._client.patch(
            "/api/v1/knowledge/files/rename",
            json={"old_path": old_path, "new_path": new_path},
        )
        _raise_for_status(response)

    def delete_file(self, path: str) -> None:
        response = self._client.delete("/api/v1/knowledge/files", params={"path": path})
        _raise_for_status(response)

    def rebuild_index(self, path: str = "") -> list[str]:
        response = self._client.post(
            "/api/v1/knowledge/rebuild-index", params={"path": path}
        )
        _raise_for_status(response)
        return response.json().get("generated_files", [])

    def get_data_structure(self, path: str = "") -> str:
        response = self._client.get(
            "/api/v1/knowledge/data-structure", params={"path": path}
        )
        _raise_for_status(response)
        return response.json().get("content", "")

    def update_data_structure(self, content: str, path: str = "") -> str:
        response = self._client.patch(
            "/api/v1/knowledge/data-structure",
            params={"path": path},
            json={"content": content},
        )
        _raise_for_status(response)
        return response.json().get("content", "")


class AsyncRAGClient:
    """异步客户端，接口与 ``RAGClient`` 一一对应。"""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        api_key: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
    ):
        self.base_url = base_url.rstrip("/")
        headers = {"X-API-Key": api_key} if api_key else {}
        self._client = httpx.AsyncClient(
            base_url=self.base_url, headers=headers, timeout=timeout
        )

    async def __aenter__(self) -> "AsyncRAGClient":
        return self

    async def __aexit__(self, *_exc) -> None:
        await self.close()

    async def close(self) -> None:
        await self._client.aclose()

    async def health(self) -> dict[str, str]:
        response = await self._client.get("/health")
        _raise_for_status(response)
        return response.json()

    async def ask(self, question: str) -> QuestionRecord:
        response = await self._client.post(
            "/api/v1/questions", json={"question": question}
        )
        _raise_for_status(response)
        return QuestionRecord.from_dict(response.json())

    async def list_questions(self, limit: int = 20, offset: int = 0) -> list[QuestionRecord]:
        response = await self._client.get(
            "/api/v1/questions", params={"limit": limit, "offset": offset}
        )
        _raise_for_status(response)
        return [QuestionRecord.from_dict(item) for item in response.json()]

    async def get_question(self, record_id: str) -> QuestionRecord:
        response = await self._client.get(f"/api/v1/questions/{record_id}")
        _raise_for_status(response)
        return QuestionRecord.from_dict(response.json())

    async def delete_question(self, record_id: str) -> None:
        response = await self._client.delete(f"/api/v1/questions/{record_id}")
        _raise_for_status(response)


__all__ = [
    "AsyncRAGClient",
    "FileNode",
    "QuestionRecord",
    "RAGClient",
    "RAGClientError",
]
