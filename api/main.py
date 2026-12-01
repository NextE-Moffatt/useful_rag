"""FastAPI entrypoint for the knowledge QA backend."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse

from .config import Settings, get_settings, validate_runtime
from .database import Database
from .schemas import (
    AskRequest,
    AskResponse,
    DataStructureResponse,
    DataStructureUpdateRequest,
    FileListResponse,
    FileNode,
    FileRenameRequest,
    FileUploadResponse,
    FolderCreateRequest,
    QuestionRecord,
    RebuildIndexResponse,
)
from .security import require_api_key
from .services import KnowledgeService, QuestionService
from .storage import StorageManager


logger = logging.getLogger(__name__)

settings: Settings = get_settings()


def get_db(request: Request) -> Database:
    return request.app.state.db


def get_storage(request: Request) -> StorageManager:
    return request.app.state.storage


def get_knowledge_service(
    db: Database = Depends(get_db),
    storage: StorageManager = Depends(get_storage),
) -> KnowledgeService:
    return KnowledgeService(db, storage)


def get_question_service(
    db: Database = Depends(get_db),
    storage: StorageManager = Depends(get_storage),
) -> QuestionService:
    return QuestionService(db, storage)


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 配置不完整就直接失败，不带着错误配置继续跑。
        validate_runtime(settings)

        db = Database(settings.database_path)
        storage = StorageManager(settings)
        db.init()
        db.ensure_default_knowledge_base(
            settings.default_knowledge_base_id,
            settings.knowledge_root,
        )

        app.state.db = db
        app.state.storage = storage
        logger.info("knowledge QA API started: knowledge=%s index=%s",
                    settings.knowledge_root, settings.index_dir)
        yield

    app = FastAPI(title=settings.app_name, lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    # 除健康检查外，所有接口都需要 API Key。
    router = APIRouter(dependencies=[Depends(require_api_key)])

    # --- questions ---

    @router.post("/api/v1/questions", response_model=AskResponse)
    def ask_question(
        payload: AskRequest,
        service: QuestionService = Depends(get_question_service),
    ) -> dict:
        return service.ask(payload.question)

    @router.get("/api/v1/questions", response_model=list[QuestionRecord])
    def list_questions(
        limit: int = Query(20, ge=1, le=100),
        offset: int = Query(0, ge=0),
        service: QuestionService = Depends(get_question_service),
    ) -> list[dict]:
        return service.list(limit=limit, offset=offset)

    @router.get("/api/v1/questions/{record_id}", response_model=QuestionRecord)
    def get_question(
        record_id: str,
        service: QuestionService = Depends(get_question_service),
    ) -> dict:
        return service.get(record_id)

    @router.delete("/api/v1/questions/{record_id}", status_code=204)
    def delete_question(
        record_id: str,
        service: QuestionService = Depends(get_question_service),
    ) -> None:
        service.delete(record_id)

    # --- knowledge file management (filesystem-style) ---

    @router.get("/api/v1/knowledge/files", response_model=FileListResponse)
    def list_knowledge_files(
        path: str = Query("", description="Directory path to list, empty for root"),
        service: KnowledgeService = Depends(get_knowledge_service),
    ) -> dict:
        items = service.list_files(path or None)
        return {"path": path, "items": items}

    @router.post("/api/v1/knowledge/folders", status_code=201)
    def create_knowledge_folder(
        payload: FolderCreateRequest,
        service: KnowledgeService = Depends(get_knowledge_service),
    ) -> dict:
        path = service.create_folder(payload.path)
        return {"path": path}

    @router.post("/api/v1/knowledge/files", response_model=FileUploadResponse)
    def upload_knowledge_file(
        file: UploadFile = File(...),
        path: str = Form("", description="Relative target path (e.g. docs/readme.md)"),
        service: KnowledgeService = Depends(get_knowledge_service),
    ) -> dict:
        file_path, size = service.upload_file(file, path or None)
        return {"path": file_path, "size": size}

    @router.get("/api/v1/knowledge/files/download")
    def download_knowledge_file(
        path: str = Query(..., description="Relative file path to download"),
        service: KnowledgeService = Depends(get_knowledge_service),
    ):
        local_path, filename = service.download_file(path)
        return FileResponse(str(local_path), filename=filename)

    @router.patch("/api/v1/knowledge/files/rename", status_code=204)
    def rename_knowledge_file(
        payload: FileRenameRequest,
        service: KnowledgeService = Depends(get_knowledge_service),
    ) -> None:
        service.rename_file(payload.old_path, payload.new_path)

    @router.delete("/api/v1/knowledge/files", status_code=204)
    def delete_knowledge_file(
        path: str = Query(..., description="Relative file or folder path to delete"),
        service: KnowledgeService = Depends(get_knowledge_service),
    ) -> None:
        service.delete_file(path)

    @router.post("/api/v1/knowledge/rebuild-index", response_model=RebuildIndexResponse)
    def rebuild_index(
        path: str = Query("", description="Optional subdirectory to rebuild, empty for entire knowledge base"),
        service: KnowledgeService = Depends(get_knowledge_service),
    ) -> dict:
        generated_files = service.rebuild_index(path or None)
        return {"generated_files": generated_files}

    @router.get("/api/v1/knowledge/data-structure", response_model=DataStructureResponse)
    def get_data_structure(
        path: str = Query("", description="Directory path, empty for root"),
        service: KnowledgeService = Depends(get_knowledge_service),
    ) -> dict:
        return service.get_data_structure(path or None)

    @router.patch("/api/v1/knowledge/data-structure", response_model=DataStructureResponse)
    def update_data_structure(
        payload: DataStructureUpdateRequest,
        path: str = Query("", description="Directory path, empty for root"),
        service: KnowledgeService = Depends(get_knowledge_service),
    ) -> dict:
        return service.update_data_structure(path or None, payload.content)

    app.include_router(router)
    return app


app = create_app()


def run_api() -> None:
    import uvicorn

    uvicorn.run("api.main:app", host=settings.host, port=settings.port, reload=False)
