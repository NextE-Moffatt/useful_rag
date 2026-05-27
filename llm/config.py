"""LLM 配置模块，用于管理 LLM 调用的相关配置"""

import os
from typing import Optional
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()


class LLMConfig:
    """LLM 配置类"""
    
    # LLM 模型配置
    MODEL: str = os.getenv("LLM_MODEL", "qwen3-max-2026-01-23")
    BASE_URL: Optional[str] = os.getenv(
        "LLM_BASE_URL", 
        "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    API_KEY: Optional[str] = os.getenv("LLM_API_KEY")
    
    # 测试配置
    TEST_ON_INIT: bool = os.getenv("LLM_TEST_ON_INIT", "false").lower() == "true"
    
    # 默认系统提示词文件路径
    DEFAULT_SYSTEM_PROMPT_FILE: Optional[str] = os.getenv("DEFAULT_SYSTEM_PROMPT_FILE")
    
    @classmethod
    def get_model(cls) -> str:
        """获取模型名称"""
        return cls.MODEL
    
    @classmethod
    def get_base_url(cls) -> Optional[str]:
        """获取基础 URL"""
        return cls.BASE_URL
    
    @classmethod
    def get_api_key(cls) -> Optional[str]:
        """获取 API 密钥"""
        return cls.API_KEY
    
    @classmethod
    def get_test_on_init(cls) -> bool:
        """获取测试初始化配置"""
        return cls.TEST_ON_INIT
