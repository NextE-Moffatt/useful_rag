# RAG API 使用示例

> 完整的 RAG API 使用指南和示例代码

## 📚 目录

- [快速开始](#快速开始)
- [Python SDK 使用](#python-sdk-使用)
- [HTTP API 调用](#http-api-调用)
- [异步任务处理](#异步任务处理)
- [文件处理示例](#文件处理示例)
- [错误处理](#错误处理)
- [最佳实践](#最佳实践)

## 🚀 快速开始

### 1. 安装依赖

```bash
cd rag-api
pip install -r requirements.txt
```

### 2. 配置环境

复制环境变量模板：

```bash
cp .env.example .env
```

编辑 `.env` 文件，设置知识库路径：

```bash
DEFAULT_KNOWLEDGE_PATH=../knowledge
```

### 3. 启动服务

```bash
python start.py
```

服务启动后，访问 http://localhost:8000/docs 查看 API 文档。

## 🐍 Python SDK 使用

### 同步客户端

```python
from rag_api import SyncRAGClient

# 创建客户端
with SyncRAGClient("http://localhost:8000") as client:
    
    # 健康检查
    health = client.health_check()
    print(f"服务状态: {health.status}")
    
    # 执行检索
    response = client.search(
        query="2026年AI Agent技术有哪些关键发展趋势？",
        knowledge_base_path="./knowledge",
        search_mode="deep",
        max_iterations=5
    )
    
    print(f"答案: {response.answer}")
    print(f"置信度: {response.confidence:.2f}")
    print(f"来源文件: {[s.file_path for s in response.sources]}")
```

### 异步客户端

```python
import asyncio
from rag_api import RAGClient

async def main():
    async with RAGClient("http://localhost:8000") as client:
        
        # 异步检索
        task = await client.async_search(
            query="帮我分析库存数据，哪些商品库存不足？",
            file_types=["excel"],
            callback_url="http://your-app.com/callback"
        )
        
        print(f"任务ID: {task.task_id}")
        
        # 等待任务完成
        result = await client.wait_for_task_completion(task.task_id)
        
        if result.status == "completed":
            print(f"检索结果: {result.result.answer}")
        else:
            print(f"任务失败: {result.error_message}")

asyncio.run(main())
```

## 🌐 HTTP API 调用

### 基础检索

```bash
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "XSS攻击的防护措施有哪些？",
    "knowledge_base_path": "./knowledge",
    "max_iterations": 5,
    "search_mode": "auto"
  }'
```

### 异步检索

```bash
# 创建异步任务
curl -X POST "http://localhost:8000/search/async" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "分析销售数据趋势",
    "file_types": ["excel"],
    "callback_url": "http://your-app.com/callback"
  }'

# 检查任务状态
curl "http://localhost:8000/search/async/{task_id}"
```

### 获取知识库结构

```bash
curl -X POST "http://localhost:8000/knowledge/structure" \
  -H "Content-Type: application/json" \
  -d '{
    "knowledge_base_path": "./knowledge",
    "max_depth": 3
  }'
```

## ⚡ 异步任务处理

### 完整的工作流示例

```python
import asyncio
from rag_api import RAGClient

class RAGTaskManager:
    def __init__(self, api_url):
        self.api_url = api_url
    
    async def process_large_query(self, query, timeout=600):
        """处理大型查询，使用异步任务"""
        async with RAGClient(self.api_url) as client:
            
            # 创建异步任务
            task = await client.async_search(
                query=query,
                timeout=timeout
            )
            
            print(f"任务已创建: {task.task_id}")
            
            # 定期检查进度
            while True:
                status = await client.get_task_status(task.task_id)
                
                if status.status == "completed":
                    return status.result
                elif status.status == "failed":
                    raise Exception(f"任务失败: {status.error_message}")
                
                # 显示进度
                if status.progress:
                    print(f"进度: {status.progress*100:.1f}%")
                
                # 等待2秒后再次检查
                await asyncio.sleep(2)
    
    async def batch_process_queries(self, queries):
        """批量处理多个查询"""
        tasks = []
        
        async with RAGClient(self.api_url) as client:
            
            # 创建所有任务
            for query in queries:
                task = await client.async_search(query=query)
                tasks.append((query, task.task_id))
            
            # 等待所有任务完成
            results = []
            for query, task_id in tasks:
                result = await client.wait_for_task_completion(task_id)
                results.append((query, result))
            
            return results

# 使用示例
async def example():
    manager = RAGTaskManager("http://localhost:8000")
    
    # 处理单个大型查询
    result = await manager.process_large_query(
        "分析2025年所有财务报告的关键指标"
    )
    print(f"结果: {result.answer}")
    
    # 批量处理
    queries = [
        "AI Agent技术发展趋势",
        "库存管理最佳实践", 
        "网络安全防护措施"
    ]
    
    results = await manager.batch_process_queries(queries)
    for query, result in results:
        print(f"查询: {query}")
        print(f"答案: {result.result.answer if result.status == 'completed' else '失败'}")

asyncio.run(example())
```

## 📄 文件处理示例

### 处理单个文件

```python
from rag_api import SyncRAGClient

with SyncRAGClient("http://localhost:8000") as client:
    
    # 处理PDF文件
    pdf_result = client.process_file(
        file_path="knowledge/AI Knowledge/2026年AI Agent智能体技术发展报告.pdf",
        process_type="extract_text"
    )
    
    if pdf_result.success:
        print(f"PDF页数: {len(pdf_result.content.get('pages', []))}")
        print(f"提取文本长度: {len(pdf_result.content.get('text_content', ''))}")
    
    # 处理Excel文件
    excel_result = client.process_file(
        file_path="knowledge/E-commerce Data/inventory.xlsx",
        process_type="analyze_data"
    )
    
    if excel_result.success:
        sheets = excel_result.content.get('sheets', [])
        for sheet in sheets:
            print(f"工作表: {sheet['sheet_name']}")
            print(f"数据维度: {sheet['shape']}")
```

### 读取文件内容

```python
# 读取文件局部内容
content = client.get_file_content(
    file_path="knowledge/data_structure.md",
    offset=0,
    limit=50
)

print(f"文件总行数: {content['total_lines']}")
print(f"读取内容: {content['content']}")
```

## 🛡️ 错误处理

### 基本错误处理

```python
from rag_api import SyncRAGClient

try:
    with SyncRAGClient("http://localhost:8000") as client:
        
        # 尝试检索
        response = client.search(
            query="测试查询",
            knowledge_base_path="/invalid/path"  # 无效路径
        )
        
except Exception as e:
    print(f"检索失败: {e}")
    
    # 根据错误类型处理
    if "404" in str(e):
        print("知识库不存在")
    elif "400" in str(e):
        print("请求参数错误")
    elif "500" in str(e):
        print("服务器内部错误")
```

### 重试机制

```python
import asyncio
from rag_api import RAGClient

async def search_with_retry(query, max_retries=3):
    """带重试的搜索函数"""
    for attempt in range(max_retries):
        try:
            async with RAGClient("http://localhost:8000") as client:
                return await client.search(query=query)
                
        except Exception as e:
            if attempt == max_retries - 1:
                raise e  # 最后一次尝试，抛出异常
            
            print(f"第{attempt+1}次尝试失败: {e}")
            await asyncio.sleep(2 ** attempt)  # 指数退避

# 使用示例
async def example():
    try:
        result = await search_with_retry("重要查询")
        print(f"检索成功: {result.answer}")
    except Exception as e:
        print(f"所有重试都失败了: {e}")

asyncio.run(example())
```

## 🏆 最佳实践

### 1. 查询优化

```python
# 好的查询
query1 = "2026年AI Agent技术的核心发展趋势和关键技术突破"

# 更好的查询（包含具体关键词）
query2 = "AI Agent 2026年 技术发展 趋势 机器学习 自然语言处理"

# 最佳实践：明确具体
query3 = "在2026年AI Agent智能体技术发展报告.pdf中，AI Agent的关键技术突破有哪些？"
```

### 2. 检索模式选择

```python
# 快速检索（简单问题）
response = client.search(query="简单问题", search_mode="fast")

# 深度检索（复杂分析）
response = client.search(query="复杂分析问题", search_mode="deep")

# 精确检索（具体文件）
response = client.search(query="具体文件中的内容", search_mode="precise")
```

### 3. 文件类型限制

```python
# 只搜索PDF文件
response = client.search(
    query="技术报告",
    file_types=["pdf"]
)

# 只搜索Excel文件
response = client.search(
    query="数据分析", 
    file_types=["excel"]
)

# 混合搜索
response = client.search(
    query="综合信息",
    file_types=["pdf", "excel", "markdown"]
)
```

### 4. 性能优化

```python
# 设置合理的超时时间
response = client.search(
    query="复杂查询",
    timeout=600,  # 10分钟
    max_iterations=8  # 增加迭代次数
)

# 使用异步处理大型任务
async def process_complex_query():
    task = await client.async_search(
        query="大型复杂查询",
        timeout=1800  # 30分钟
    )
    
    # 非阻塞等待
    return await client.wait_for_task_completion(task.task_id)
```

### 5. 监控和日志

```python
import logging
from rag_api import SyncRAGClient

# 配置日志
logging.basicConfig(level=logging.INFO)

with SyncRAGClient("http://localhost:8000") as client:
    
    # 记录检索统计
    response = client.search(query="监控示例")
    
    logging.info(f"检索统计:")
    logging.info(f"  查询: {response.query}")
    logging.info(f"  耗时: {response.search_time:.2f}秒")
    logging.info(f"  迭代次数: {response.iterations}")
    logging.info(f"  搜索文件数: {response.total_files_searched}")
    logging.info(f"  置信度: {response.confidence:.2f}")
```

## 🔧 高级用法

### 自定义检索策略

```python
from rag_api.core.search_engine import SearchEngineFactory, SearchMode

# 创建自定义检索引擎
engine = SearchEngineFactory.create_engine(
    search_mode=SearchMode.DEEP,
    knowledge_base_path="./knowledge"
)

# 直接使用引擎（高级用法）
result = engine.search(
    query="高级查询",
    keywords=["自定义", "关键词"],
    max_iterations=10
)
```

### 集成到现有系统

```python
from fastapi import FastAPI, HTTPException
from rag_api import SyncRAGClient

app = FastAPI()

@app.post("/api/rag/search")
async def rag_search_endpoint(query: str, knowledge_path: str = None):
    """将RAG API集成到现有FastAPI应用"""
    try:
        with SyncRAGClient("http://localhost:8000") as client:
            response = client.search(
                query=query,
                knowledge_base_path=knowledge_path
            )
            return {
                "success": True,
                "data": response.dict()
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

---

## 📞 技术支持

如果遇到问题，请：

1. 检查服务是否正常运行：`http://localhost:8000/health`
2. 查看日志文件：`tail -f rag_api.log`
3. 验证知识库路径是否正确
4. 检查依赖是否完整安装

更多信息请参考主文档：[README.md](README.md)