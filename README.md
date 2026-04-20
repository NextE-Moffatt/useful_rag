# RAG Skill API 接口

> 为本地知识库检索 Skill 提供的外部调用接口，支持 RESTful API 和 Python SDK 两种调用方式。

## 📋 功能特性

✅ **完整的 Skill 功能封装** - 支持所有 RAG Skill 的核心功能  
✅ **多格式文件支持** - PDF、Excel、Markdown 等格式自动处理  
✅ **分层索引导航** - 智能目录结构识别和导航  
✅ **渐进式检索** - 避免全文加载，按需局部读取  
✅ **异步处理** - 支持长时间检索任务的异步处理  
✅ **错误处理** - 完善的异常处理和状态跟踪  

## 🏗️ 架构设计

```
rag-api/
├── app.py                 # FastAPI 主应用
├── core/
│   ├── __init__.py
│   ├── skill_wrapper.py   # Skill 调用封装层
│   ├── file_processor.py  # 文件处理引擎
│   └── search_engine.py   # 检索引擎
├── models/
│   ├── __init__.py
│   ├── request_models.py  # 请求数据模型
│   └── response_models.py # 响应数据模型
├── utils/
│   ├── __init__.py
│   ├── logger.py          # 日志配置
│   └── config.py          # 配置管理
└── tests/
    ├── __init__.py
    └── test_api.py        # API 测试
```

## 🔌 API 接口规范

### 基础接口

#### 1. 健康检查
- **GET** `/health`
- 返回服务状态和版本信息

#### 2. 知识库检索
- **POST** `/search`
- 支持多种检索模式和参数配置

#### 3. 异步检索任务
- **POST** `/search/async` - 创建异步检索任务
- **GET** `/search/async/{task_id}` - 获取任务状态和结果

### 高级接口

#### 4. 知识库管理
- **GET** `/knowledge/structure` - 获取知识库目录结构
- **POST** `/knowledge/refresh` - 刷新知识库索引

#### 5. 文件处理
- **POST** `/files/process` - 单独处理特定文件
- **GET** `/files/{file_path}/content` - 获取文件内容（局部）

## 📊 数据模型

### 请求模型

```python
class SearchRequest:
    query: str                    # 查询问题
    knowledge_base_path: str = None  # 知识库路径（可选）
    max_iterations: int = 5       # 最大迭代次数
    file_types: List[str] = None  # 限制文件类型
    search_mode: str = "auto"     # 检索模式
```

### 响应模型

```python
class SearchResponse:
    answer: str                   # 回答内容
    sources: List[SourceInfo]     # 来源信息
    confidence: float             # 置信度
    search_time: float            # 检索耗时
    iterations: int               # 实际迭代次数
```

## 🚀 快速开始

### 安装依赖

```bash
pip install fastapi uvicorn pandas pdfplumber PyPDF2 psutil
```

### 启动服务

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

### 使用示例

#### Python SDK 调用

```python
from rag_api import RAGClient

client = RAGClient(base_url="http://localhost:8000")

# 同步检索
response = client.search(
    query="2026年AI Agent技术有哪些关键发展趋势？",
    knowledge_base_path="./knowledge"
)

print(f"答案: {response.answer}")
print(f"来源: {[s.file_path for s in response.sources]}")
```

#### HTTP API 调用

```bash
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "帮我分析一下库存数据，哪些商品库存不足？",
    "knowledge_base_path": "./knowledge"
  }'
```

## 🔧 配置选项

### 环境变量配置

```bash
# 服务配置
RAG_API_HOST=0.0.0.0
RAG_API_PORT=8000

# 知识库配置
DEFAULT_KNOWLEDGE_PATH=./knowledge
MAX_SEARCH_ITERATIONS=5

# 文件处理配置
PDF_EXTRACT_METHOD=pdftotext
EXCEL_READ_ROWS=50
```

### 运行时配置

所有配置都可以通过 API 请求参数动态调整，支持细粒度的检索控制。

## 🛠️ 开发指南

### 扩展新的文件类型

1. 在 `core/file_processor.py` 中添加新的处理器类
2. 实现 `process_file()` 方法
3. 在 `FileProcessorFactory` 中注册处理器

### 自定义检索策略

1. 继承 `core/search_engine.py` 中的 `BaseSearchEngine`
2. 实现自定义的检索逻辑
3. 通过 `search_mode` 参数选择策略

## 📈 性能监控

API 提供详细的性能指标：
- 检索响应时间
- 文件处理耗时
- 内存使用情况
- 错误率统计

## 🔒 安全考虑

- 输入验证和清理
- 路径遍历攻击防护
- 文件大小限制
- 请求频率限制

---

## 📞 技术支持

如有问题或建议，请参考原始 RAG Skill 文档或提交 Issue。