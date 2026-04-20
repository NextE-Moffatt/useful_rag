#!/usr/bin/env python3
"""
RAG API 简单测试脚本
展示通过 Skill 实现对知识库的读取
"""

import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from client import SyncRAGClient


def simple_rag_test():
    """简单的 RAG 测试案例"""
    print("=" * 50)
    
    try:
        # 创建客户端
        with SyncRAGClient("http://localhost:8000") as client:
            
            # 测试案例：查询 AI 技术发展趋势
            query = "2026年AI Agent技术有哪些关键发展趋势？"
            
            print(f"查询问题: {query}")
            print("正在通过 Skill 检索知识库...")
            
            # 执行检索
            response = client.search(
                query=query,
                knowledge_base_path="./knowledge"
            )
            
            print("检索完成")
            print("-" * 50)
            
            # 显示结果
            print(f"答案: {response.answer}")
            print(f"置信度: {response.confidence:.2f}")
            print(f"检索耗时: {response.search_time:.2f}秒")
            print(f"迭代次数: {response.iterations}")
            print(f"搜索文件数: {response.total_files_searched}")
            
            # 显示来源
            if response.sources:
                print("\n来源文件:")
                for i, source in enumerate(response.sources, 1):
                    print(f"   {i}. {source.file_path}")
                    if source.page_number:
                        print(f"      第{source.page_number}页")
                    if source.content_preview:
                        preview = source.content_preview[:100] + "..." if len(source.content_preview) > 100 else source.content_preview
                        print(f"      内容: {preview}")
                    print(f"      相关性: {source.relevance_score:.2f}")
            
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        print("请确保 RAG API 服务正在运行: python start.py")


if __name__ == "__main__":
    simple_rag_test()