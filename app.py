from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import asyncio
import uuid
import time
from datetime import datetime
from typing import Dict, Any

from models.request_models import (
    SearchRequest, AsyncSearchRequest, FileProcessRequest,
    KnowledgeStructureRequest, RefreshIndexRequest
)
from models.response_models import (
    SearchResponse, AsyncSearchResponse, TaskStatusResponse,
    FileProcessResponse, KnowledgeStructureResponse, HealthResponse, ErrorResponse
)
from core.skill_wrapper import RAGSkillWrapper
from core.file_processor import FileProcessingEngine
from core.search_engine import SearchEngineFactory, SearchMode
from utils.logger import logger
from utils.config import Config


# 全局变量
skill_wrapper = None
file_engine = None
task_manager = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global skill_wrapper, file_engine
    
    # 启动时初始化
    logger.info("初始化 RAG API 服务...")
    
    try:
        skill_wrapper = RAGSkillWrapper()
        file_engine = FileProcessingEngine()
        logger.info("RAG API 服务初始化完成")
    except Exception as e:
        logger.error(f"初始化失败: {str(e)}")
        raise
    
    yield
    
    # 关闭时清理
    logger.info("关闭 RAG API 服务...")
    task_manager.clear()


# 创建 FastAPI 应用
app = FastAPI(
    title="RAG Skill API",
    description="本地知识库检索 Skill 的外部调用接口",
    version="1.0.0",
    lifespan=lifespan
)

# 添加 CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TaskManager:
    """任务管理器"""
    
    @staticmethod
    def create_task(task_id: str, task_type: str, request: Any) -> Dict[str, Any]:
        """创建任务"""
        task_info = {
            "task_id": task_id,
            "task_type": task_type,
            "request": request,
            "status": "pending",
            "created_at": datetime.now(),
            "updated_at": datetime.now(),
            "progress": 0.0,
            "result": None,
            "error": None
        }
        
        task_manager[task_id] = task_info
        return task_info
    
    @staticmethod
    def update_task(task_id: str, **kwargs):
        """更新任务状态"""
        if task_id in task_manager:
            task_manager[task_id].update(kwargs)
            task_manager[task_id]["updated_at"] = datetime.now()
    
    @staticmethod
    def get_task(task_id: str) -> Dict[str, Any]:
        """获取任务信息"""
        return task_manager.get(task_id)
    
    @staticmethod
    def cleanup_old_tasks():
        """清理过期任务"""
        current_time = datetime.now()
        expired_tasks = []
        
        for task_id, task_info in task_manager.items():
            # 清理超过1小时的任务
            if (current_time - task_info["created_at"]).total_seconds() > 3600:
                expired_tasks.append(task_id)
        
        for task_id in expired_tasks:
            del task_manager[task_id]
        
        if expired_tasks:
            logger.info(f"清理了 {len(expired_tasks)} 个过期任务")


# 错误处理
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """全局异常处理"""
    logger.error(f"全局异常: {str(exc)}")
    
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal Server Error",
            message=str(exc),
            timestamp=datetime.now()
        ).dict()
    )


# API 路由
@app.get("/", summary="API 根路径")
async def root():
    """API 根路径"""
    return {
        "message": "RAG Skill API 服务运行中",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse, summary="健康检查")
async def health_check():
    """健康检查接口"""
    import psutil
    import os
    
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        uptime=time.time() - process.create_time(),
        memory_usage={
            "rss": memory_info.rss,
            "vms": memory_info.vms
        },
        active_tasks=len([t for t in task_manager.values() if t["status"] == "processing"]),
        total_searches=len([t for t in task_manager.values() if t["task_type"] == "search"])
    )


@app.post("/search", response_model=SearchResponse, summary="同步检索")
async def search(request: SearchRequest):
    """同步知识库检索"""
    if not skill_wrapper:
        raise HTTPException(status_code=503, detail="服务未就绪")
    
    try:
        logger.info(f"开始同步检索: {request.query}")
        
        # 执行检索
        response = skill_wrapper.search(request)
        
        logger.info(f"同步检索完成: {request.query} (置信度: {response.confidence:.2f})")
        
        return response
        
    except Exception as e:
        logger.error(f"同步检索失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"检索失败: {str(e)}")


@app.post("/search/async", response_model=AsyncSearchResponse, summary="异步检索")
async def async_search(request: AsyncSearchRequest, background_tasks: BackgroundTasks):
    """异步知识库检索"""
    if not skill_wrapper:
        raise HTTPException(status_code=503, detail="服务未就绪")
    
    # 生成任务ID
    task_id = str(uuid.uuid4())
    
    # 创建任务
    TaskManager.create_task(task_id, "search", request)
    
    # 在后台执行任务
    background_tasks.add_task(execute_async_search, task_id, request)
    
    return AsyncSearchResponse(
        task_id=task_id,
        status="pending",
        created_at=datetime.now()
    )


@app.get("/search/async/{task_id}", response_model=TaskStatusResponse, summary="获取异步任务状态")
async def get_async_task_status(task_id: str):
    """获取异步任务状态"""
    task_info = TaskManager.get_task(task_id)
    
    if not task_info:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    return TaskStatusResponse(
        task_id=task_id,
        status=task_info["status"],
        created_at=task_info["created_at"],
        updated_at=task_info["updated_at"],
        progress=task_info["progress"],
        result=task_info["result"],
        error_message=task_info["error"]
    )


@app.post("/knowledge/structure", response_model=KnowledgeStructureResponse, summary="获取知识库结构")
async def get_knowledge_structure(request: KnowledgeStructureRequest):
    """获取知识库目录结构"""
    if not skill_wrapper:
        raise HTTPException(status_code=503, detail="服务未就绪")
    
    knowledge_path = request.knowledge_base_path or Config.DEFAULT_KNOWLEDGE_PATH
    
    try:
        structure = skill_wrapper.get_knowledge_structure(knowledge_path)
        
        return KnowledgeStructureResponse(**structure)
        
    except Exception as e:
        logger.error(f"获取知识库结构失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"获取结构失败: {str(e)}")


@app.post("/knowledge/refresh", summary="刷新知识库索引")
async def refresh_knowledge_index(request: RefreshIndexRequest):
    """刷新知识库索引"""
    # 这里可以实现索引刷新逻辑
    # 目前返回成功消息
    
    knowledge_path = request.knowledge_base_path or Config.DEFAULT_KNOWLEDGE_PATH
    
    return {
        "message": "索引刷新请求已接收",
        "knowledge_base_path": knowledge_path,
        "force_refresh": request.force_refresh,
        "timestamp": datetime.now()
    }


@app.post("/files/process", response_model=FileProcessResponse, summary="处理文件")
async def process_file(request: FileProcessRequest):
    """处理单个文件"""
    if not file_engine:
        raise HTTPException(status_code=503, detail="服务未就绪")
    
    start_time = time.time()
    
    try:
        logger.info(f"开始处理文件: {request.file_path}")
        
        # 处理文件
        result = file_engine.process_file(request.file_path)
        
        processing_time = time.time() - start_time
        
        logger.info(f"文件处理完成: {request.file_path} (耗时: {processing_time:.2f}s)")
        
        return FileProcessResponse(
            file_path=request.file_path,
            process_type=request.process_type,
            success=True,
            content=result,
            processing_time=processing_time
        )
        
    except Exception as e:
        processing_time = time.time() - start_time
        logger.error(f"文件处理失败: {str(e)}")
        
        return FileProcessResponse(
            file_path=request.file_path,
            process_type=request.process_type,
            success=False,
            error_message=str(e),
            processing_time=processing_time
        )


@app.get("/files/{file_path:path}/content", summary="获取文件内容")
async def get_file_content(file_path: str, offset: int = 0, limit: int = 200):
    """获取文件内容（局部读取）"""
    # 安全验证
    if ".." in file_path or file_path.startswith("/"):
        raise HTTPException(status_code=400, detail="无效的文件路径")
    
    try:
        # 读取文件内容
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # 计算读取范围
        start = max(0, offset)
        end = min(len(lines), offset + limit)
        
        content = ''.join(lines[start:end])
        
        return {
            "file_path": file_path,
            "content": content,
            "offset": offset,
            "limit": limit,
            "total_lines": len(lines),
            "read_lines": end - start
        }
        
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="文件不存在")
    except Exception as e:
        logger.error(f"读取文件失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"读取失败: {str(e)}")


# 后台任务函数
async def execute_async_search(task_id: str, request: AsyncSearchRequest):
    """执行异步检索任务"""
    try:
        # 更新任务状态为处理中
        TaskManager.update_task(task_id, status="processing", progress=0.1)
        
        # 模拟处理过程
        await asyncio.sleep(1)  # 模拟处理时间
        
        # 执行检索
        response = skill_wrapper.search(request)
        
        # 更新任务状态为完成
        TaskManager.update_task(
            task_id,
            status="completed",
            progress=1.0,
            result=response.dict()
        )
        
        logger.info(f"异步检索任务完成: {task_id}")
        
        # 如果有回调URL，发送通知
        if request.callback_url:
            await send_callback_notification(request.callback_url, task_id, response)
            
    except Exception as e:
        logger.error(f"异步检索任务失败 {task_id}: {str(e)}")
        TaskManager.update_task(
            task_id,
            status="failed",
            error=str(e)
        )


async def send_callback_notification(callback_url: str, task_id: str, response: SearchResponse):
    """发送回调通知"""
    try:
        import httpx
        
        async with httpx.AsyncClient() as client:
            payload = {
                "task_id": task_id,
                "status": "completed",
                "result": response.dict()
            }
            
            await client.post(callback_url, json=payload, timeout=10)
            logger.info(f"回调通知发送成功: {callback_url}")
            
    except Exception as e:
        logger.error(f"回调通知发送失败: {str(e)}")


# 定时任务：清理过期任务
@app.on_event("startup")
async def startup_event():
    """启动时执行"""
    # 启动定时清理任务
    asyncio.create_task(periodic_task_cleanup())


async def periodic_task_cleanup():
    """定期清理过期任务"""
    while True:
        await asyncio.sleep(Config.TASK_CLEANUP_INTERVAL)
        TaskManager.cleanup_old_tasks()


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app:app",
        host=Config.HOST,
        port=Config.PORT,
        reload=Config.DEBUG,
        log_level=Config.LOG_LEVEL.lower()
    )