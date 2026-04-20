#!/usr/bin/env python3
"""
RAG API 服务启动脚本
"""

import os
import sys
import uvicorn
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# 直接导入模块
from utils.config import Config
from utils.logger import logger


def check_dependencies():
    """检查依赖是否安装"""
    required_packages = [
        "fastapi", "uvicorn", "pydantic", "pandas", 
        "pdfplumber", "PyPDF2", "loguru", "httpx", "psutil"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        logger.error(f"缺少依赖包: {', '.join(missing_packages)}")
        logger.info("请运行: pip install -r requirements.txt")
        return False
    
    return True


def check_knowledge_base():
    """检查知识库目录"""
    knowledge_path = Config.DEFAULT_KNOWLEDGE_PATH
    
    if not os.path.exists(knowledge_path):
        logger.warning(f"默认知识库目录不存在: {knowledge_path}")
        logger.info("请确保知识库目录存在或通过环境变量设置正确的路径")
        return False
    
    if not os.path.isdir(knowledge_path):
        logger.error(f"知识库路径不是目录: {knowledge_path}")
        return False
    
    logger.info(f"知识库目录: {knowledge_path}")
    return True


def main():
    """主函数"""
    logger.info("启动 RAG API 服务...")
    
    # 检查依赖
    if not check_dependencies():
        sys.exit(1)
    
    # 检查知识库
    check_knowledge_base()
    
    # 显示配置信息
    config_info = Config.to_dict()
    logger.info("服务配置:")
    for key, value in config_info.items():
        logger.info(f"  {key}: {value}")
    
    # 启动服务
    logger.info(f"启动服务在 {Config.HOST}:{Config.PORT}")
    logger.info(f"API 文档: http://{Config.HOST}:{Config.PORT}/docs")
    
    try:
        uvicorn.run(
            "app:app",
            host=Config.HOST,
            port=Config.PORT,
            reload=Config.DEBUG,
            log_level=Config.LOG_LEVEL.lower()
        )
    except KeyboardInterrupt:
        logger.info("服务已停止")
    except Exception as e:
        logger.error(f"服务启动失败: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()