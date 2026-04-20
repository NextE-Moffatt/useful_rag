import os
from typing import Dict, Any
from dotenv import load_dotenv

load_dotenv()


class Config:
    """配置管理类"""
    
    # 服务配置
    HOST = os.getenv("RAG_API_HOST", "0.0.0.0")
    PORT = int(os.getenv("RAG_API_PORT", "8000"))
    DEBUG = os.getenv("RAG_API_DEBUG", "false").lower() == "true"
    
    # 知识库配置
    DEFAULT_KNOWLEDGE_PATH = os.getenv("DEFAULT_KNOWLEDGE_PATH", "./knowledge")
    MAX_SEARCH_ITERATIONS = int(os.getenv("MAX_SEARCH_ITERATIONS", "5"))
    DEFAULT_TIMEOUT = int(os.getenv("DEFAULT_TIMEOUT", "300"))
    
    # 文件处理配置
    PDF_EXTRACT_METHOD = os.getenv("PDF_EXTRACT_METHOD", "pdftotext")
    EXCEL_READ_ROWS = int(os.getenv("EXCEL_READ_ROWS", "50"))
    MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", "104857600"))  # 100MB
    
    # 任务管理配置
    MAX_CONCURRENT_TASKS = int(os.getenv("MAX_CONCURRENT_TASKS", "10"))
    TASK_CLEANUP_INTERVAL = int(os.getenv("TASK_CLEANUP_INTERVAL", "3600"))  # 1小时
    
    # 大模型配置
    LLM_MODEL = os.getenv("LLM_MODEL", "qwen3-max-2026-01-23")
    LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://coding.dashscope.aliyuncs.com/v1")
    LLM_API_KEY = os.getenv("LLM_API_KEY", "***REDACTED***")
    LLM_ENABLED = os.getenv("LLM_ENABLED", "true").lower() == "true"
    
    # 安全配置
    ALLOWED_FILE_EXTENSIONS = {
        '.pdf', '.xlsx', '.xls', '.md', '.txt', '.csv', '.json'
    }
    
    # 日志配置
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE = os.getenv("LOG_FILE", "rag_api.log")
    
    @classmethod
    def validate_knowledge_path(cls, path: str) -> bool:
        """验证知识库路径是否安全有效"""
        if not path:
            return False
        
        # 防止路径遍历攻击
        if ".." in path or path.startswith("/"):
            return False
            
        # 检查路径是否存在且为目录
        return os.path.exists(path) and os.path.isdir(path)
    
    @classmethod
    def get_allowed_extensions(cls) -> set:
        """获取允许的文件扩展名"""
        return cls.ALLOWED_FILE_EXTENSIONS
    
    @classmethod
    def to_dict(cls) -> Dict[str, Any]:
        """将配置转换为字典"""
        return {
            "host": cls.HOST,
            "port": cls.PORT,
            "debug": cls.DEBUG,
            "default_knowledge_path": cls.DEFAULT_KNOWLEDGE_PATH,
            "max_search_iterations": cls.MAX_SEARCH_ITERATIONS,
            "default_timeout": cls.DEFAULT_TIMEOUT,
            "pdf_extract_method": cls.PDF_EXTRACT_METHOD,
            "excel_read_rows": cls.EXCEL_READ_ROWS,
            "max_file_size": cls.MAX_FILE_SIZE,
            "max_concurrent_tasks": cls.MAX_CONCURRENT_TASKS,
            "task_cleanup_interval": cls.TASK_CLEANUP_INTERVAL,
            "llm_model": cls.LLM_MODEL,
            "llm_base_url": cls.LLM_BASE_URL,
            "llm_enabled": cls.LLM_ENABLED,
            "log_level": cls.LOG_LEVEL,
            "log_file": cls.LOG_FILE
        }