"""Application services for API routes."""

from __future__ import annotations

import shutil
import time
import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile

from knowledge_qa import KnowledgeBaseQA

from .database import Database, utc_now
from .schemas import DataStructureResponse, FileNode
from .storage import StorageManager


class KnowledgeService:
    """Manages files and index for the single default knowledge base."""

    def __init__(self, db: Database, storage: StorageManager):
        self.db = db
        self.storage = storage

    def _get_default_kb(self) -> dict:
        kb = self.db.get_default_knowledge_base()
        if not kb:
            raise HTTPException(status_code=500, detail="Default knowledge base not configured")
        return kb

    def list_files(self, directory: str | None = None) -> list[FileNode]:
        kb = self._get_default_kb()
        root = self.storage.materialize(kb)
        target = root / directory if directory else root
        if not target.exists():
            raise HTTPException(status_code=404, detail="Directory not found")
        return self._build_tree(target, root)

    def create_folder(self, path: str) -> str:
        kb = self._get_default_kb()
        root = self.storage.materialize(kb)
        target = root / path
        if target.exists():
            raise HTTPException(status_code=400, detail="Path already exists")
        target.mkdir(parents=True, exist_ok=True)
        return path

    def upload_file(
        self,
        upload: UploadFile,
        target_path: str | None,
    ) -> tuple[str, int]:
        kb = self._get_default_kb()
        try:
            info = self.storage.upload_file(kb, upload, target_path)
            return info.path, info.size
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    def download_file(self, file_path: str) -> tuple[Path, str]:
        """Returns (local_path, filename) for StreamingResponse."""
        kb = self._get_default_kb()
        root = self.storage.materialize(kb)
        safe = _safe_path_component(file_path)
        target = root / safe
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return target, target.name

    def delete_file(self, file_path: str) -> None:
        kb = self._get_default_kb()
        root = self.storage.materialize(kb)
        safe = _safe_path_component(file_path)
        target = root / safe
        if not target.exists():
            raise HTTPException(status_code=404, detail="File or folder not found")
        if target.is_file():
            target.unlink()
        else:
            shutil.rmtree(target)

    def rename_file(self, old_path: str, new_path: str) -> None:
        kb = self._get_default_kb()
        root = self.storage.materialize(kb)
        old = root / _safe_path_component(old_path)
        new = root / _safe_path_component(new_path)
        if not old.exists():
            raise HTTPException(status_code=404, detail="Source not found")
        if new.exists():
            raise HTTPException(status_code=400, detail="Destination already exists")
        new.parent.mkdir(parents=True, exist_ok=True)
        old.rename(new)

    def rebuild_index(self, path: str | None = None) -> list[str]:
        from .storage import rebuild_data_structure

        kb = self._get_default_kb()
        root = self.storage.materialize(kb)
        target = root / path if path else root
        if not target.exists():
            raise HTTPException(status_code=404, detail="Path not found")
        try:
            llm_caller = self.storage._get_llm_caller()
            return rebuild_data_structure(target, root, llm_caller=llm_caller)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    def get_data_structure(self, path: str | None = None) -> DataStructureResponse:
        kb = self._get_default_kb()
        root = self.storage.materialize(kb)
        target = root / _safe_path_component(path) if path else root
        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=404, detail="Directory not found")
        ds_file = target / "data_structure.md"
        if ds_file.exists():
            content = ds_file.read_text(encoding="utf-8")
        else:
            content = ""
        rel = target.relative_to(root) if target != root else ""
        return DataStructureResponse(path=str(rel), content=content)

    def update_data_structure(self, path: str | None, content: str) -> DataStructureResponse:
        kb = self._get_default_kb()
        root = self.storage.materialize(kb)
        target = root / _safe_path_component(path) if path else root
        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=404, detail="Directory not found")
        ds_file = target / "data_structure.md"
        ds_file.write_text(content, encoding="utf-8")
        rel = target.relative_to(root) if target != root else ""
        return DataStructureResponse(path=str(rel), content=content)

    @staticmethod
    def _build_tree(directory: Path, root: Path) -> list[FileNode]:
        nodes: list[FileNode] = []
        try:
            entries = sorted(directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except PermissionError:
            return nodes

        for entry in entries:
            if entry.name.startswith(".") or entry.name == "__pycache__":
                continue
            rel = str(entry.relative_to(root))
            if entry.is_dir():
                children = KnowledgeService._build_tree(entry, root)
                nodes.append(FileNode(name=entry.name, path=rel, is_directory=True, children=children))
            else:
                nodes.append(FileNode(name=entry.name, path=rel, is_directory=False, size=entry.stat().st_size))
        return nodes


class QuestionService:
    def __init__(self, db: Database, storage: StorageManager):
        self.db = db
        self.storage = storage

    def _get_default_kb(self) -> dict:
        kb = self.db.get_default_knowledge_base()
        if not kb:
            raise HTTPException(status_code=500, detail="Default knowledge base not configured")
        return kb

    def ask(self, question: str) -> dict:
        knowledge_base = self._get_default_kb()

        record_id = uuid.uuid4().hex
        created_at = utc_now()
        self.db.create_question_record(
            {
                "id": record_id,
                "question": question,
                "answer": "",
                "status": "running",
                "error": None,
                "relevant_files": "[]",
                "created_at": created_at,
                "completed_at": None,
                "duration_ms": None,
            }
        )

        started = time.perf_counter()
        try:
            local_path = self.storage.materialize(knowledge_base)
            qa = KnowledgeBaseQA(knowledge_path=str(local_path))
            result = qa.answer_question_with_sources(question)
            relevant_files = self._to_relative_files(local_path, result["relevant_files"])
            completed_at = utc_now()
            duration_ms = int((time.perf_counter() - started) * 1000)
            return self.db.update_question_record(
                record_id,
                {
                    "answer": result["answer"],
                    "status": "success",
                    "error": None,
                    "relevant_files": relevant_files,
                    "completed_at": completed_at,
                    "duration_ms": duration_ms,
                },
            )
        except Exception as exc:
            completed_at = utc_now()
            duration_ms = int((time.perf_counter() - started) * 1000)
            record = self.db.update_question_record(
                record_id,
                {
                    "answer": "",
                    "status": "failed",
                    "error": str(exc),
                    "relevant_files": [],
                    "completed_at": completed_at,
                    "duration_ms": duration_ms,
                },
            )
            raise HTTPException(status_code=500, detail=record["error"]) from exc

    def list(
        self,
        *,
        limit: int,
        offset: int,
    ) -> list[dict]:
        return self.db.list_question_records(limit=limit, offset=offset)

    def get(self, record_id: str) -> dict:
        record = self.db.get_question_record(record_id)
        if not record:
            raise HTTPException(status_code=404, detail="Question record not found")
        return record

    def delete(self, record_id: str) -> None:
        deleted = self.db.delete_question_record(record_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Question record not found")

    @staticmethod
    def _to_relative_files(root: Path, files: list[str]) -> list[str]:
        relative_files: list[str] = []
        resolved_root = root.resolve()
        for file_path in files:
            path = Path(file_path)
            try:
                relative_files.append(str(path.resolve().relative_to(resolved_root)))
            except ValueError:
                relative_files.append(str(file_path))
        return relative_files


def _safe_path_component(path: str) -> str:
    from pathlib import PurePosixPath

    raw = path.strip().replace("\\", "/")
    pure = PurePosixPath(raw)
    if pure.is_absolute():
        raise ValueError("Invalid path")
    parts = [p for p in pure.parts if p not in {"", "."}]
    if not parts or any(p == ".." for p in parts):
        raise ValueError("Invalid path")
    return str(PurePosixPath(*parts))
