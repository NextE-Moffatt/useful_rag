from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum


class SearchMode(str, Enum):
    AUTO = "auto"
    FAST = "fast"
    DEEP = "deep"
    PRECISE = "precise"


class FileType(str, Enum):
    PDF = "pdf"
    EXCEL = "excel"
    MARKDOWN = "markdown"
    TEXT = "text"
    ALL = "all"


class SearchRequest(BaseModel):
    """检索请求模型"""
    query: str = Field(..., description="查询问题", min_length=1, max_length=1000)
    knowledge_base_path: Optional[str] = Field(
        default=None,
        description="知识库路径，默认为 ./knowledge"
    )
    max_iterations: int = Field(
        default=5,
        ge=1,
        le=10,
        description="最大迭代检索次数"
    )
    file_types: Optional[List[FileType]] = Field(
        default=None,
        description="限制检索的文件类型"
    )
    search_mode: SearchMode = Field(
        default=SearchMode.AUTO,
        description="检索模式"
    )
    keywords: Optional[List[str]] = Field(
        default=None,
        description="自定义关键词列表"
    )
    timeout: Optional[int] = Field(
        default=300,
        ge=30,
        le=1800,
        description="超时时间（秒）"
    )


class AsyncSearchRequest(SearchRequest):
    """异步检索请求模型"""
    callback_url: Optional[str] = Field(
        default=None,
        description="回调URL，检索完成后通知"
    )


class FileProcessRequest(BaseModel):
    """文件处理请求模型"""
    file_path: str = Field(..., description="文件路径")
    process_type: str = Field(..., description="处理类型：extract_text, analyze_data")
    options: Optional[Dict[str, Any]] = Field(
        default=None,
        description="处理选项"
    )


class KnowledgeStructureRequest(BaseModel):
    """知识库结构查询请求"""
    knowledge_base_path: Optional[str] = Field(
        default=None,
        description="知识库路径"
    )
    max_depth: int = Field(
        default=3,
        ge=1,
        le=10,
        description="最大目录深度"
    )


class RefreshIndexRequest(BaseModel):
    """刷新索引请求"""
    knowledge_base_path: Optional[str] = Field(
        default=None,
        description="知识库路径"
    )
    force_refresh: bool = Field(
        default=False,
        description="强制刷新所有索引"
    )