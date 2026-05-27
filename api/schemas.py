"""Pydantic schemas used by API endpoints."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)


class AskResponse(BaseModel):
    id: str
    question: str
    answer: str
    status: str
    relevant_files: list[str]
    created_at: str
    completed_at: Optional[str] = None
    duration_ms: Optional[int] = None


class QuestionRecord(AskResponse):
    error: Optional[str] = None


class FileNode(BaseModel):
    name: str
    path: str
    is_directory: bool
    size: int = 0
    children: list["FileNode"] = []


class FileListResponse(BaseModel):
    path: str
    items: list[FileNode]


class FileUploadResponse(BaseModel):
    path: str
    size: int


class FolderCreateRequest(BaseModel):
    path: str = Field(..., min_length=1, description="Relative path of the folder to create")


class DataStructureResponse(BaseModel):
    path: str
    content: str


class DataStructureUpdateRequest(BaseModel):
    content: str = Field(..., min_length=1)


class FileRenameRequest(BaseModel):
    old_path: str = Field(..., min_length=1)
    new_path: str = Field(..., min_length=1)


class RebuildIndexResponse(BaseModel):
    generated_files: list[str]
