from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


class TaskStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class SourceInfo(BaseModel):
    """来源信息模型"""
    file_path: str = Field(..., description="文件路径")
    file_type: str = Field(..., description="文件类型")
    page_number: Optional[int] = Field(default=None, description="页码")
    line_range: Optional[str] = Field(default=None, description="行号范围")
    content_preview: str = Field(..., description="内容预览")
    relevance_score: float = Field(..., ge=0, le=1, description="相关性分数")


class SearchResponse(BaseModel):
    """检索响应模型"""
    answer: str = Field(..., description="回答内容")
    sources: List[SourceInfo] = Field(default=[], description="来源信息列表")
    confidence: float = Field(..., ge=0, le=1, description="置信度")
    search_time: float = Field(..., description="检索耗时（秒）")
    iterations: int = Field(..., description="实际迭代次数")
    total_files_searched: int = Field(..., description="搜索的文件总数")
    keywords_used: List[str] = Field(default=[], description="使用的关键词")
    search_mode: str = Field(..., description="使用的检索模式")


class AsyncSearchResponse(BaseModel):
    """异步检索响应模型"""
    task_id: str = Field(..., description="任务ID")
    status: TaskStatus = Field(..., description="任务状态")
    created_at: datetime = Field(..., description="创建时间")
    estimated_completion_time: Optional[datetime] = Field(
        default=None,
        description="预计完成时间"
    )
    progress: Optional[float] = Field(
        default=None,
        ge=0,
        le=1,
        description="进度（0-1）"
    )


class TaskStatusResponse(BaseModel):
    """任务状态响应模型"""
    task_id: str = Field(..., description="任务ID")
    status: TaskStatus = Field(..., description="任务状态")
    created_at: datetime = Field(..., description="创建时间")
    updated_at: datetime = Field(..., description="最后更新时间")
    progress: Optional[float] = Field(default=None, description="进度")
    result: Optional[SearchResponse] = Field(default=None, description="检索结果")
    error_message: Optional[str] = Field(default=None, description="错误信息")


class FileProcessResponse(BaseModel):
    """文件处理响应模型"""
    file_path: str = Field(..., description="文件路径")
    process_type: str = Field(..., description="处理类型")
    success: bool = Field(..., description="处理是否成功")
    content: Optional[Dict[str, Any]] = Field(default=None, description="处理结果")
    error_message: Optional[str] = Field(default=None, description="错误信息")
    processing_time: float = Field(..., description="处理耗时")


class DirectoryInfo(BaseModel):
    """目录信息模型"""
    path: str = Field(..., description="目录路径")
    name: str = Field(..., description="目录名称")
    file_count: int = Field(..., description="文件数量")
    subdirectory_count: int = Field(..., description="子目录数量")
    data_structure_available: bool = Field(..., description="是否有data_structure.md")
    description: Optional[str] = Field(default=None, description="目录描述")


class KnowledgeStructureResponse(BaseModel):
    """知识库结构响应模型"""
    knowledge_base_path: str = Field(..., description="知识库路径")
    total_directories: int = Field(..., description="总目录数")
    total_files: int = Field(..., description="总文件数")
    file_type_distribution: Dict[str, int] = Field(..., description="文件类型分布")
    directory_tree: List[DirectoryInfo] = Field(..., description="目录树")
    generated_at: datetime = Field(..., description="生成时间")


class HealthResponse(BaseModel):
    """健康检查响应模型"""
    status: str = Field(..., description="服务状态")
    version: str = Field(..., description="API版本")
    uptime: float = Field(..., description="运行时间（秒）")
    memory_usage: Dict[str, float] = Field(..., description="内存使用情况")
    active_tasks: int = Field(..., description="活跃任务数")
    total_searches: int = Field(..., description="总检索次数")


class ErrorResponse(BaseModel):
    """错误响应模型"""
    error: str = Field(..., description="错误类型")
    message: str = Field(..., description="错误信息")
    details: Optional[Dict[str, Any]] = Field(default=None, description="错误详情")
    timestamp: datetime = Field(..., description="错误时间")