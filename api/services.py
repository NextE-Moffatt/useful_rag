"""Application services for API routes."""

from __future__ import annotations

import logging
import shutil
import time
import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile

from knowledge_qa import KnowledgeBaseQA

from .database import Database, utc_now
from .grounding import GroundingError, assert_citations_grounded
from .schemas import DataStructureResponse, FileNode
from .security import ensure_writable_location, resolve_within
from .storage import StorageManager


logger = logging.getLogger(__name__)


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

    def _knowledge_root(self) -> Path:
        kb = self._get_default_kb()
        # 统一解析为真实路径：macOS 上 /var 与 /private/var 是同一目录的不同写法，
        # 若根目录不 resolve，后续 relative_to 会因字符串前缀不一致而报错。
        return self.storage.materialize(kb).resolve()

    def _index_root(self) -> Path:
        self.storage.index_dir.mkdir(parents=True, exist_ok=True)
        return self.storage.index_dir.resolve()

    # --- read operations ---

    def list_files(self, directory: str | None = None) -> list[FileNode]:
        root = self._knowledge_root()
        target = resolve_within(root, directory)
        if not target.exists():
            raise HTTPException(status_code=404, detail="Directory not found")
        if not target.is_dir():
            raise HTTPException(status_code=400, detail="Path is not a directory")
        return self._build_tree(target, root)

    def download_file(self, file_path: str) -> tuple[Path, str]:
        """Returns (local_path, filename) for StreamingResponse."""
        root = self._knowledge_root()
        target = resolve_within(root, file_path)
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return target, target.name

    # --- write operations ---

    def create_folder(self, path: str) -> str:
        root = self._knowledge_root()
        target = ensure_writable_location(root, path)
        if not target.name:
            raise HTTPException(status_code=400, detail="Invalid folder path")
        if target.exists():
            raise HTTPException(status_code=400, detail="Path already exists")
        target.mkdir(parents=True, exist_ok=True)
        return str(target.relative_to(root))

    def upload_file(
        self,
        upload: UploadFile,
        target_path: str | None,
    ) -> tuple[str, int]:
        kb = self._get_default_kb()
        root = self.storage.materialize(kb)
        # 上传路径必须先落地到知识库之内，再交给存储层处理。
        if target_path:
            ensure_writable_location(root, target_path)
        try:
            info = self.storage.upload_file(kb, upload, target_path)
            return info.path, info.size
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    def delete_file(self, file_path: str) -> None:
        root = self._knowledge_root()
        target = resolve_within(root, file_path)
        if target == root.resolve():
            raise HTTPException(status_code=400, detail="Refusing to delete the knowledge root")
        if not target.exists():
            raise HTTPException(status_code=404, detail="File or folder not found")
        if target.is_file():
            target.unlink()
        else:
            shutil.rmtree(target)

    def rename_file(self, old_path: str, new_path: str) -> None:
        root = self._knowledge_root()
        old = resolve_within(root, old_path)
        new = ensure_writable_location(root, new_path)
        if not old.exists():
            raise HTTPException(status_code=404, detail="Source not found")
        if new.exists():
            raise HTTPException(status_code=400, detail="Destination already exists")
        new.parent.mkdir(parents=True, exist_ok=True)
        old.rename(new)

    # --- index operations (written to the overlay directory, not the knowledge dir) ---

    def rebuild_index(self, path: str | None = None) -> list[str]:
        kb = self._get_default_kb()
        root = self.storage.materialize(kb)
        target = resolve_within(root, path)
        if not target.exists():
            raise HTTPException(status_code=404, detail="Path not found")
        try:
            return self.storage.rebuild_index(kb, target)
        except Exception as exc:
            logger.exception("重建索引失败")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    def _index_file_for(self, directory: Path, root: Path) -> Path:
        relative = directory.relative_to(root) if directory != root else Path("")
        return self._index_root() / relative / "data_structure.md"

    def get_data_structure(self, path: str | None = None) -> DataStructureResponse:
        root = self._knowledge_root()
        target = resolve_within(root, path)
        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=404, detail="Directory not found")
        ds_file = self._index_file_for(target, root)
        if not ds_file.exists():
            # 兼容历史数据：索引仍写在知识库目录里的情况。
            legacy = target / "data_structure.md"
            ds_file = legacy if legacy.exists() else ds_file
        content = ds_file.read_text(encoding="utf-8") if ds_file.exists() else ""
        rel = target.relative_to(root)
        return DataStructureResponse(path=str(rel), content=content)

    def update_data_structure(self, path: str | None, content: str) -> DataStructureResponse:
        root = self._knowledge_root()
        target = resolve_within(root, path)
        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=404, detail="Directory not found")
        ds_file = self._index_file_for(target, root)
        ds_file.parent.mkdir(parents=True, exist_ok=True)
        ds_file.write_text(content, encoding="utf-8")
        rel = target.relative_to(root)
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
            qa = KnowledgeBaseQA(
                knowledge_path=str(local_path),
                index_path=str(self.storage.index_dir),
            )
            result = qa.answer_question_with_sources(question)
            relevant_files = self._to_relative_files(local_path, result["relevant_files"])

            # 引用硬校验：引用必须能反查到真实文件，否则视为不可信，明确失败。
            assert_citations_grounded(
                answer=result["answer"],
                files=relevant_files,
                root=local_path,
                quotes=result.get("citations"),
            )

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
        except GroundingError as exc:
            duration_ms = int((time.perf_counter() - started) * 1000)
            logger.warning("引用校验未通过: %s", exc)
            self.db.update_question_record(
                record_id,
                {
                    "answer": "",
                    "status": "failed",
                    "error": f"引用校验未通过: {exc}",
                    "relevant_files": [],
                    "completed_at": utc_now(),
                    "duration_ms": duration_ms,
                },
            )
            raise HTTPException(status_code=502, detail="答案引用无法核实，已拒绝返回") from exc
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
