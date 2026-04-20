#!/usr/bin/env python3
"""
RAG API 大模型集成测试脚本
测试大模型集成后的检索功能
"""

import asyncio
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from client import RAGClient, SyncRAGClient
from core.llm_client import get_llm_client
from utils.config import Config


def test_llm_client():
    """测试大模型客户端连接"""
    print("=== 测试大模型客户端 ===")
    
    try:
        llm_client = get_llm_client()
        
        if llm_client.is_available():
            print("✅ 大模型客户端连接成功")
            print(f"   模型: {Config.LLM_MODEL}")
            print(f"   API URL: {Config.LLM_BASE_URL}")
            
            # 测试简单调用
            test_response = llm_client.call_llm("请回复 'Hello, RAG API!'")
            if test_response:
                print(f"✅ 大模型调用测试成功")
                print(f"   响应: {test_response}")
            else:
                print("❌ 大模型调用测试失败")
                
        else:
            print("❌ 大模型客户端不可用")
            print("   请检查 API 密钥和网络连接")
            
    except Exception as e:
        print(f"❌ 大模型客户端测试失败: {e}")
    
    print()


def test_query_enhancement():
    """测试查询理解功能"""
    print("=== 测试查询理解功能 ===")
    
    try:
        llm_client = get_llm_client()
        
        if llm_client.is_available():
            test_queries = [
                "2026年AI Agent技术有哪些关键发展趋势？",
                "帮我分析一下库存数据，哪些商品库存不足？",
                "XSS攻击的防护措施有哪些？"
            ]
            
            for query in test_queries:
                print(f"\n原始查询: {query}")
                enhanced = llm_client.enhance_query(query)
                
                if enhanced:
                    print(f"✅ 查询理解成功")
                    print(f"   优化查询: {enhanced.get('enhanced_query', 'N/A')}")
                    print(f"   关键词: {enhanced.get('keywords', [])}")
                    print(f"   文件类型: {enhanced.get('file_types', [])}")
                    print(f"   搜索策略: {enhanced.get('search_strategy', 'N/A')}")
                else:
                    print("❌ 查询理解失败")
                    
        else:
            print("大模型不可用，跳过查询理解测试")
            
    except Exception as e:
        print(f"❌ 查询理解测试失败: {e}")
    
    print()


def test_sync_search():
    """测试同步检索功能"""
    print("=== 测试同步检索功能 ===")
    
    try:
        with SyncRAGClient("http://localhost:8000") as client:
            
            # 健康检查
            health = client.health_check()
            print(f"服务状态: {health.status}")
            print(f"大模型启用: {health.memory_usage.get('llm_enabled', '未知')}")
            
            # 测试检索
            test_cases = [
                {
                    "query": "2026年AI Agent技术有哪些关键发展趋势？",
                    "description": "AI 技术趋势查询"
                },
                {
                    "query": "帮我分析一下库存数据，哪些商品库存不足？", 
                    "description": "业务数据分析查询"
                },
                {
                    "query": "XSS攻击的防护措施有哪些？",
                    "description": "安全知识查询"
                }
            ]
            
            for i, test_case in enumerate(test_cases, 1):
                print(f"\n--- 测试用例 {i}: {test_case['description']} ---")
                print(f"查询: {test_case['query']}")
                
                try:
                    response = client.search(
                        query=test_case["query"],
                        knowledge_base_path="./knowledge",
                        search_mode="deep"
                    )
                    
                    print(f"✅ 检索成功")
                    print(f"   答案长度: {len(response.answer)} 字符")
                    print(f"   置信度: {response.confidence:.2f}")
                    print(f"   检索耗时: {response.search_time:.2f}秒")
                    print(f"   迭代次数: {response.iterations}")
                    print(f"   搜索文件数: {response.total_files_searched}")
                    
                    # 显示部分答案
                    answer_preview = response.answer[:200] + "..." if len(response.answer) > 200 else response.answer
                    print(f"   答案预览: {answer_preview}")
                    
                    # 显示来源
                    if response.sources:
                        print(f"   来源文件:")
                        for source in response.sources[:3]:  # 最多显示3个来源
                            print(f"     - {source.file_path} (相关性: {source.relevance_score:.2f})")
                    
                except Exception as e:
                    print(f"❌ 检索失败: {e}")
                    
    except Exception as e:
        print(f"❌ 同步检索测试失败: {e}")
    
    print()


async def test_async_search():
    """测试异步检索功能"""
    print("=== 测试异步检索功能 ===")
    
    try:
        async with RAGClient("http://localhost:8000") as client:
            
            # 创建异步任务
            task = await client.async_search(
                query="分析2025年所有财务报告的关键指标",
                knowledge_base_path="./knowledge",
                search_mode="deep",
                timeout=600
            )
            
            print(f"✅ 异步任务创建成功")
            print(f"   任务ID: {task.task_id}")
            print(f"   任务状态: {task.status}")
            
            # 等待任务完成
            print("等待任务完成...")
            result = await client.wait_for_task_completion(task.task_id, poll_interval=2.0)
            
            if result.status == "completed":
                print(f"✅ 异步任务完成")
                print(f"   答案长度: {len(result.result.answer)} 字符")
                print(f"   置信度: {result.result.confidence:.2f}")
                
                # 显示部分答案
                answer_preview = result.result.answer[:150] + "..." if len(result.result.answer) > 150 else result.result.answer
                print(f"   答案预览: {answer_preview}")
                
            else:
                print(f"❌ 异步任务失败: {result.error_message}")
                
    except Exception as e:
        print(f"❌ 异步检索测试失败: {e}")
    
    print()


def test_knowledge_structure():
    """测试知识库结构查询"""
    print("=== 测试知识库结构查询 ===")
    
    try:
        with SyncRAGClient("http://localhost:8000") as client:
            
            structure = client.get_knowledge_structure("./knowledge")
            
            print(f"✅ 知识库结构查询成功")
            print(f"   知识库路径: {structure.knowledge_base_path}")
            print(f"   总目录数: {structure.total_directories}")
            print(f"   总文件数: {structure.total_files}")
            print(f"   文件类型分布: {structure.file_type_distribution}")
            
            # 显示前几个目录
            if structure.directory_tree:
                print(f"   目录结构 (前5个):")
                for dir_info in structure.directory_tree[:5]:
                    print(f"     - {dir_info.path} ({dir_info.file_count} 个文件)")
                    
    except Exception as e:
        print(f"❌ 知识库结构查询失败: {e}")
    
    print()


def test_llm_answer_generation():
    """测试大模型答案生成功能"""
    print("=== 测试大模型答案生成功能 ===")
    
    try:
        llm_client = get_llm_client()
        
        if llm_client.is_available():
            # 模拟检索到的上下文
            mock_context = [
                {
                    "file_path": "knowledge/AI Knowledge/2026年AI Agent智能体技术发展报告.pdf",
                    "file_type": "pdf",
                    "page_number": 15,
                    "line_range": "120-135",
                    "content_preview": "AI Agent 技术在 2026 年的主要发展趋势包括自主决策能力提升、多模态交互增强、行业应用深化等。具体表现在：1）自主决策能力从简单规则转向复杂推理；2）多模态交互支持语音、图像、文本的深度融合；3）行业应用从单一场景扩展到全业务流程。"
                },
                {
                    "file_path": "knowledge/AI Knowledge/OpenAI深度报告：大模型王者，引领AGI之路.pdf",
                    "file_type": "pdf",
                    "page_number": 8,
                    "line_range": "45-60", 
                    "content_preview": "大模型技术在 AI Agent 发展中的关键作用体现在自然语言理解、知识推理、任务规划等能力。GPT系列模型的突破为 Agent 提供了强大的底层能力支持，使得 Agent 能够更好地理解用户意图并进行复杂任务处理。"
                }
            ]
            
            query = "2026年AI Agent技术有哪些关键发展趋势？"
            
            answer = llm_client.generate_answer(query, mock_context)
            
            if answer:
                print(f"✅ 答案生成成功")
                print(f"   查询: {query}")
                print(f"   答案长度: {len(answer)} 字符")
                print(f"   答案内容:")
                print(f"   {answer}")
            else:
                print("❌ 答案生成失败")
                
        else:
            print("大模型不可用，跳过答案生成测试")
            
    except Exception as e:
        print(f"❌ 答案生成测试失败: {e}")
    
    print()


def main():
    """主测试函数"""
    print("🚀 RAG API 大模型集成测试开始")
    print("=" * 60)
    
    # 显示配置信息
    print("📋 当前配置:")
    print(f"   大模型启用: {Config.LLM_ENABLED}")
    print(f"   模型: {Config.LLM_MODEL}")
    print(f"   API URL: {Config.LLM_BASE_URL}")
    print(f"   知识库路径: {Config.DEFAULT_KNOWLEDGE_PATH}")
    print()
    
    # 执行测试
    test_llm_client()
    test_query_enhancement()
    test_sync_search()
    
    # 异步测试需要单独运行
    # asyncio.run(test_async_search())
    
    test_knowledge_structure()
    test_llm_answer_generation()
    
    print("🎉 测试完成")
    print("=" * 60)


if __name__ == "__main__":
    # 确保服务正在运行
    print("⚠️  请确保 RAG API 服务正在运行: python start.py")
    print("   服务地址: http://localhost:8000")
    print()
    
    main()