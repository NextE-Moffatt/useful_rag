"""Knowledge base file storage adapters."""

from __future__ import annotations

import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Optional

from fastapi import UploadFile

from .config import Settings


SUPPORTED_EXTENSIONS = {".pdf", ".xlsx", ".xls", ".txt", ".md", ".csv", ".json"}


@dataclass(frozen=True)
class FileInfo:
    path: str
    size: int
    storage_type: str


def _safe_relative_path(path: str | None, fallback_name: str = "") -> str:
    raw = (path or fallback_name).strip().replace("\\", "/")
    if not raw:
        raw = fallback_name
    pure = PurePosixPath(raw)
    if pure.is_absolute():
        raise ValueError("Invalid relative file path")
    parts = [part for part in pure.parts if part not in {"", "."}]
    if not parts or any(part == ".." for part in parts):
        raise ValueError("Invalid relative file path")
    return str(PurePosixPath(*parts))


def rebuild_data_structure(
    root: Path,
    base: Path | None = None,
    *,
    llm_caller=None,
    index_root: Path | None = None,
) -> list[str]:
    """Generate lightweight data_structure.md files for every folder under `root`.

    If `base` is given, generated file paths are relative to `base` (the knowledge
    base root), so callers can rebuild a subtree while keeping paths consistent.

    If `index_root` is given, index files are written into that overlay directory
    instead of back into the knowledge directory. This keeps the knowledge mount
    read-only and avoids polluting user data with generated files.
    """
    generated: list[str] = []
    # 统一解析为真实路径，避免 /var 与 /private/var 这类同目录异名导致 relative_to 失败。
    root = root.resolve()
    if not root.exists():
        root.mkdir(parents=True, exist_ok=True)

    base = (base or root).resolve()
    if index_root is not None:
        index_root = index_root.resolve()
        index_root.mkdir(parents=True, exist_ok=True)

    from .structure_index import describe_path_with_llm

    for current in sorted([root, *[p for p in root.rglob("*") if p.is_dir()]]):
        children = [
            child
            for child in sorted(current.iterdir(), key=lambda item: item.name.lower())
            if not child.name.startswith(".")
            and child.name != "__pycache__"
            and child.name != "data_structure.md"
        ]
        if not children:
            continue

        lines = ["# Data Structure", ""]
        for child in children:
            display_name = f"{child.name}/" if child.is_dir() else child.name
            lines.append(f"- {display_name}")
            lines.append(f"- 用途：{describe_path_with_llm(child, llm_caller)}")

        if index_root is None:
            target = current / "data_structure.md"
        else:
            relative_dir = current.relative_to(base)
            target = index_root / relative_dir / "data_structure.md"

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        generated.append(str(target.relative_to(index_root or base)))

    return generated


class StorageManager:
    """Routes file operations to local filesystem or MinIO."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.settings.local_knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.settings.minio_cache_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir = settings.index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)

    def materialize(self, knowledge_base: dict) -> Path:
        if knowledge_base["storage_type"] == "local":
            local_path = Path(knowledge_base["local_path"]).expanduser()
            local_path.mkdir(parents=True, exist_ok=True)
            return local_path
        if knowledge_base["storage_type"] == "minio":
            return self._sync_minio_to_local(knowledge_base)
        raise ValueError(f"Unsupported storage type: {knowledge_base['storage_type']}")

    def list_files(self, knowledge_base: dict) -> list[FileInfo]:
        if knowledge_base["storage_type"] == "local":
            root = self.materialize(knowledge_base)
            return [
                FileInfo(str(path.relative_to(root)), path.stat().st_size, "local")
                for path in sorted(root.rglob("*"))
                if path.is_file()
            ]
        return self._list_minio_files(knowledge_base)

    def upload_file(
        self,
        knowledge_base: dict,
        upload: UploadFile,
        target_path: Optional[str] = None,
    ) -> FileInfo:
        relative_path = _safe_relative_path(target_path, upload.filename or uuid.uuid4().hex)
        suffix = Path(relative_path).suffix.lower()
        if suffix and suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file extension: {suffix}")

        if knowledge_base["storage_type"] == "local":
            root = self.materialize(knowledge_base)
            target = root / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            size = self._copy_upload(upload, target)
            return FileInfo(relative_path, size, "local")

        return self._upload_minio_file(knowledge_base, upload, relative_path)

    def delete_file(self, knowledge_base: dict, file_path: str) -> bool:
        relative_path = _safe_relative_path(file_path)
        if knowledge_base["storage_type"] == "local":
            root = self.materialize(knowledge_base)
            target = root / relative_path
            if not target.exists() or not target.is_file():
                return False
            target.unlink()
            return True
        return self._delete_minio_file(knowledge_base, relative_path)

    @staticmethod
    def _get_llm_caller():
        """Lazily create an LLMCaller if LLM_API_KEY is set."""
        import os

        if not os.getenv("LLM_API_KEY"):
            return None
        try:
            from llm.llm_client import LLMCaller

            return LLMCaller()
        except Exception:
            return None

    def rebuild_index(self, knowledge_base: dict, target: Path | None = None) -> list[str]:
        """Rebuild index files into the overlay directory (never into knowledge)."""

        local_root = self.materialize(knowledge_base)
        target = target or local_root
        llm_caller = self._get_llm_caller()
        generated = rebuild_data_structure(
            target,
            local_root,
            llm_caller=llm_caller,
            index_root=self.index_dir,
        )
        if knowledge_base["storage_type"] == "minio":
            client = self._minio_client()
            bucket = knowledge_base["minio_bucket"]
            for relative_path in generated:
                source = self.index_dir / relative_path
                object_name = self._minio_object_name(knowledge_base, relative_path)
                client.fput_object(bucket, object_name, str(source))
        return generated

    @staticmethod
    def _copy_upload(upload: UploadFile, target: Path) -> int:
        upload.file.seek(0)
        with target.open("wb") as output:
            shutil.copyfileobj(upload.file, output)
        return target.stat().st_size

    def _minio_client(self):
        try:
            from minio import Minio
        except ImportError as exc:
            raise RuntimeError("MinIO support requires the 'minio' package") from exc

        if not (
            self.settings.minio_endpoint
            and self.settings.minio_access_key
            and self.settings.minio_secret_key
        ):
            raise RuntimeError("MINIO_ENDPOINT, MINIO_ACCESS_KEY and MINIO_SECRET_KEY are required")

        return Minio(
            self.settings.minio_endpoint,
            access_key=self.settings.minio_access_key,
            secret_key=self.settings.minio_secret_key,
            secure=self.settings.minio_secure,
        )

    def ensure_minio_bucket(self, bucket: str) -> None:
        client = self._minio_client()
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)

    def _sync_minio_to_local(self, knowledge_base: dict) -> Path:
        client = self._minio_client()
        bucket = knowledge_base["minio_bucket"]
        prefix = self._minio_prefix(knowledge_base)
        local_root = self.settings.minio_cache_dir / knowledge_base["id"]
        local_root.mkdir(parents=True, exist_ok=True)

        for item in client.list_objects(bucket, prefix=prefix, recursive=True):
            if item.is_dir:
                continue
            relative_name = item.object_name[len(prefix) :].lstrip("/")
            if not relative_name:
                continue
            target = local_root / _safe_relative_path(relative_name)
            target.parent.mkdir(parents=True, exist_ok=True)
            client.fget_object(bucket, item.object_name, str(target))

        return local_root

    def _list_minio_files(self, knowledge_base: dict) -> list[FileInfo]:
        client = self._minio_client()
        bucket = knowledge_base["minio_bucket"]
        prefix = self._minio_prefix(knowledge_base)
        files: list[FileInfo] = []
        for item in client.list_objects(bucket, prefix=prefix, recursive=True):
            if item.is_dir:
                continue
            relative_name = item.object_name[len(prefix) :].lstrip("/")
            files.append(FileInfo(relative_name, item.size or 0, "minio"))
        return files

    def _upload_minio_file(
        self,
        knowledge_base: dict,
        upload: UploadFile,
        relative_path: str,
    ) -> FileInfo:
        client = self._minio_client()
        bucket = knowledge_base["minio_bucket"]
        object_name = self._minio_object_name(knowledge_base, relative_path)
        upload.file.seek(0, 2)
        size = upload.file.tell()
        upload.file.seek(0)
        client.put_object(bucket, object_name, upload.file, size)
        return FileInfo(relative_path, size, "minio")

    def _delete_minio_file(self, knowledge_base: dict, relative_path: str) -> bool:
        client = self._minio_client()
        bucket = knowledge_base["minio_bucket"]
        object_name = self._minio_object_name(knowledge_base, relative_path)
        client.remove_object(bucket, object_name)
        return True

    @staticmethod
    def _minio_prefix(knowledge_base: dict) -> str:
        prefix = (knowledge_base.get("minio_prefix") or "").strip("/")
        if prefix:
            return f"{prefix}/"
        return ""

    @staticmethod
    def _minio_object_name(knowledge_base: dict, relative_path: str) -> str:
        prefix = (knowledge_base.get("minio_prefix") or "").strip("/")
        if prefix:
            return f"{prefix}/{relative_path}"
        return relative_path
