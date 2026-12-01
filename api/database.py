"""SQLite persistence for knowledge bases and question records."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_dict(row: sqlite3.Row | None) -> Optional[dict[str, Any]]:
    if row is None:
        return None
    return dict(row)


class Database:
    """Small SQLite repository used by the API layer."""

    def __init__(self, database_path: Path):
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.database_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init(self) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS knowledge_bases (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    storage_type TEXT NOT NULL,
                    local_path TEXT,
                    minio_bucket TEXT,
                    minio_prefix TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS question_records (
                    id TEXT PRIMARY KEY,
                    knowledge_base_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    error TEXT,
                    relevant_files TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    duration_ms INTEGER,
                    FOREIGN KEY (knowledge_base_id) REFERENCES knowledge_bases(id)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_question_records_created_at
                ON question_records(created_at DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_question_records_knowledge_base_id
                ON question_records(knowledge_base_id)
                """
            )

    def ensure_default_knowledge_base(
        self,
        knowledge_base_id: str,
        local_path: Path,
    ) -> None:
        local_path_str = str(local_path)
        existing = self.get_default_knowledge_base()
        if existing:
            if (
                existing.get("storage_type") != "local"
                or existing.get("local_path") != local_path_str
                or existing.get("minio_bucket") is not None
                or existing.get("minio_prefix")
            ):
                with self.connect() as conn:
                    conn.execute(
                        """
                        UPDATE knowledge_bases
                        SET storage_type = ?,
                            local_path = ?,
                            minio_bucket = NULL,
                            minio_prefix = '',
                            updated_at = ?
                        WHERE id = ?
                        """,
                        ("local", local_path_str, utc_now(), knowledge_base_id),
                    )
            return
        now = utc_now()
        self.create_knowledge_base(
            {
                "id": knowledge_base_id,
                "name": "Default Knowledge Base",
                "description": "Project bundled knowledge directory.",
                "storage_type": "local",
                "local_path": local_path_str,
                "minio_bucket": None,
                "minio_prefix": "",
                "created_at": now,
                "updated_at": now,
            }
        )

    def get_default_knowledge_base(self) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM knowledge_bases WHERE id = 'default'",
            ).fetchone()
        return _row_to_dict(row)

    def get_knowledge_base(self, knowledge_base_id: str) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM knowledge_bases WHERE id = ?",
                (knowledge_base_id,),
            ).fetchone()
        return _row_to_dict(row)

    def create_knowledge_base(self, item: dict[str, Any]) -> dict[str, Any]:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO knowledge_bases (
                    id, name, description, storage_type, local_path,
                    minio_bucket, minio_prefix, created_at, updated_at
                )
                VALUES (
                    :id, :name, :description, :storage_type, :local_path,
                    :minio_bucket, :minio_prefix, :created_at, :updated_at
                )
                """,
                item,
            )
        found = self.get_knowledge_base(item["id"])
        assert found is not None
        return found

    def create_question_record(self, item: dict[str, Any]) -> dict[str, Any]:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO question_records (
                    id, knowledge_base_id, question, answer, status, error,
                    relevant_files, created_at, completed_at, duration_ms
                )
                VALUES (
                    :id, :knowledge_base_id, :question, :answer, :status, :error,
                    :relevant_files, :created_at, :completed_at, :duration_ms
                )
                """,
                {
                    **item,
                    "knowledge_base_id": item.get("knowledge_base_id", "default"),
                },
            )
        found = self.get_question_record(item["id"])
        assert found is not None
        return found

    def update_question_record(self, record_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        if "relevant_files" in updates and not isinstance(updates["relevant_files"], str):
            updates["relevant_files"] = json.dumps(updates["relevant_files"], ensure_ascii=False)
        assignments = ", ".join(f"{key} = :{key}" for key in updates)
        params = {"id": record_id, **updates}
        with self.connect() as conn:
            conn.execute(
                f"UPDATE question_records SET {assignments} WHERE id = :id",
                params,
            )
        found = self.get_question_record(record_id)
        assert found is not None
        return found

    def list_question_records(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM question_records
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                [limit, offset],
            ).fetchall()
        return [self._decode_question_record(dict(row)) for row in rows]

    def get_question_record(self, record_id: str) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM question_records WHERE id = ?",
                (record_id,),
            ).fetchone()
        if row is None:
            return None
        return self._decode_question_record(dict(row))

    def delete_question_record(self, record_id: str) -> bool:
        with self.connect() as conn:
            cursor = conn.execute(
                "DELETE FROM question_records WHERE id = ?",
                (record_id,),
            )
        return cursor.rowcount > 0

    @staticmethod
    def _decode_question_record(row: dict[str, Any]) -> dict[str, Any]:
        try:
            row["relevant_files"] = json.loads(row.get("relevant_files") or "[]")
        except json.JSONDecodeError:
            row["relevant_files"] = []
        return row
