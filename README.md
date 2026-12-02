# 本地知识库问答服务

面向本地文件目录的 RAG 问答服务：用分层目录索引定位文件，渐进式阅读局部片段，再由大模型基于片段作答并给出可核验的引用。

一个仓库、一条检索链路、一套接口。命令行、HTTP API、Python SDK 三种用法共用同一内核。

---

## 目录结构

```
.
├── api/                   # HTTP 服务层
│   ├── main.py            # 路由与生命周期
│   ├── services.py        # 业务编排：文件管理、问答、索引
│   ├── storage.py         # 本地 / MinIO 存储适配、索引生成
│   ├── structure_index.py # 文件内容预览 + LLM 生成目录描述
│   ├── security.py        # 路径边界校验、API Key 鉴权
│   ├── grounding.py       # 引用硬校验
│   ├── database.py        # SQLite：问答记录、知识库元数据
│   ├── schemas.py         # 请求/响应模型
│   └── config.py          # 配置与启动校验
├── knowledge_qa.py        # 检索内核：ProgressiveRetriever + 问答编排
├── llm/                   # LLM 客户端（OpenAI 兼容）
├── client/                # Python SDK（同步 / 异步）
├── prompts/qa_prompt.txt  # 生成提示词
├── tests/                 # 回归测试
├── .agent/skills/         # 早期 Agent Skill 的设计说明（文档性质，不参与运行）
└── knowledge/             # 知识库目录（需自备，不入库）
```

---

## 快速开始

### 0. 准备知识库

仓库不含示例数据（体积大且多为第三方文档）。把你自己的文档放进 `knowledge/`，按目录组织即可：

```bash
mkdir -p knowledge/
# 把 PDF / Excel / Markdown 放进去，可以自由分子目录
```

目录结构建议：每个子目录放一份 `data_structure.md` 说明用途，检索会先读它做导航。不写也能跑，只是退化为按文件名与内容匹配。

### 1. 配置

```bash
cp .env.example .env
```

至少填写两项：

```bash
LLM_API_KEY=你的密钥
API_KEY=自定义的服务访问密钥
```

缺少 `LLM_API_KEY` 时服务会**启动失败**，不会带着错误配置静默运行。

### 2. 安装与启动

```bash
pip install -r requirements.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

或使用入口脚本：

```bash
python -c "from api.main import run_api; run_api()"
```

启动后：

- 接口文档：http://127.0.0.1:8000/docs
- 健康检查：http://127.0.0.1:8000/health

### 命令行调试（不起服务）

```bash
python knowledge_qa.py -q "重庆市有哪些人工智能应用场景"
python knowledge_qa.py -q "..." -k ./knowledge
```

未配置 `LLM_API_KEY` 时会直接退出（退出码 2）并提示配置位置，不会先把检索白跑一遍。`LLM_API_KEY` 等配置一律写在 `.env`，不要写进 `.env.example`（后者会被提交）。

### 3. Docker

```bash
docker compose up -d
```

`knowledge/` 以只读方式挂载，索引产物写入 `data/index/`，不会回写知识库目录。请先按「步骤 0」准备好本地 `knowledge/`。

---

## 鉴权

除 `/health` 外，所有接口都需要请求头：

```
X-API-Key: <API_KEY>
```

`API_KEY` 为空且 `API_REQUIRE_AUTH=false` 时不校验，仅用于本地调试。

---

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查（无需鉴权） |
| POST | `/api/v1/questions` | 提问，同步返回答案与命中文件 |
| GET | `/api/v1/questions` | 分页查询历史问答 |
| GET | `/api/v1/questions/{id}` | 单条记录 |
| DELETE | `/api/v1/questions/{id}` | 删除记录 |
| GET | `/api/v1/knowledge/files?path=` | 列出目录 |
| POST | `/api/v1/knowledge/folders` | 新建目录 |
| POST | `/api/v1/knowledge/files` | 上传文件（multipart） |
| GET | `/api/v1/knowledge/files/download?path=` | 下载文件 |
| PATCH | `/api/v1/knowledge/files/rename` | 重命名 |
| DELETE | `/api/v1/knowledge/files?path=` | 删除文件或目录 |
| POST | `/api/v1/knowledge/rebuild-index?path=` | 重建索引（写入 `data/index`） |
| GET | `/api/v1/knowledge/data-structure?path=` | 读取目录索引内容 |
| PATCH | `/api/v1/knowledge/data-structure?path=` | 覆写目录索引内容 |

示例：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/questions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"question":"三一重工 2025 年 Q3 营业收入是多少？"}'
```

返回：

```json
{
  "id": "9f2c...",
  "question": "三一重工 2025 年 Q3 营业收入是多少？",
  "answer": "……",
  "status": "success",
  "relevant_files": ["Financial Report Data/三一重工 2025 Q3.pdf"],
  "created_at": "2026-12-01T10:00:00+00:00",
  "completed_at": "2026-12-01T10:00:08+00:00",
  "duration_ms": 8123
}
```

---

## Python SDK

```python
from client import RAGClient

with RAGClient("http://127.0.0.1:8000", api_key="你的 API_KEY") as client:
    record = client.ask("哪些商品库存低于安全库存？")
    print(record.answer)
    print(record.relevant_files)

    for node in client.list_files():
        print(node.path, node.is_directory)

    client.rebuild_index()
```

异步版本：

```python
from client import AsyncRAGClient

async with AsyncRAGClient("http://127.0.0.1:8000", api_key="...") as client:
    record = await client.ask("XSS 的防护措施有哪些？")
```

---

## 检索是怎么工作的

1. **分层导航**：每个目录有一份 `data_structure.md`，描述下属目录与文件的用途。检索先读索引给文件打分，而不是遍历全文。
2. **候选排序**：结合索引命中、路径命中、文件名命中、少量内容命中，取前 8 个候选。
3. **渐进式阅读**：最多 5 轮，每轮挑一个还没充分读过的文件，只取命中行附近的窗口（Markdown 优先按章节），单文件最多 3 个片段。
4. **上下文编排**：片段按来源文件分组注入提示词，避免模型把同一文件的多个片段当成多个文档。
5. **结构化生成与引用校验**：模型按约定返回 `{"answer": "...", "citations": [{"file": "…", "quote": "…"}]}`。解析后逐条校验：文件必须真实存在，`quote` 必须在原文中逐字命中（忽略空白与中文标点差异）。校验不通过直接失败，不返回不可信答案。模型未按格式返回时降级为纯文本，仅校验文件存在性。

索引产物位于 `data/index/`，与知识库目录分离，因此知识库可以是只读挂载。

### 结构化输出的三层保障

端点只支持 `response_format={"type": "json_object"}`（保证语法合法，**不支持 `json_schema`**），所以结构校验必须自己做：

| 层 | 做法 |
|---|---|
| 请求 | 每题都带 `json_object`；端点不认时回退普通调用 |
| 校验 | Pydantic `AnswerPayload`：`answer` 非空；`citations` 必须是对象数组，`file`/`quote` 非空且 `quote` ≤200 字 |
| 重试 | 校验不通过时把错误原因回喂模型，重试一次 |
| 降级 | 仍不通过则保留可用部分，原因写进日志与 `answer_issue` |

已知失败模式与处理：

| 现象 | 原因 | 处理 |
|---|---|---|
| 内容全是空格、`finish_reason=stop` | API 把无法识别为 JSON 的输出替换成空格（U+0020），这是端点行为，不是模型空答 | 判为「空白内容」，不做无意义重试，直接给出明确原因 |
| `finish_reason=length` | 推理模型的思考过程吃掉了 `max_tokens` | 预算翻倍重试一次 |
| JSON 合法但字段类型错 | 模型不守约 | Pydantic 报错 → 回喂重试一次 |

`citations` 允许缺省为空数组——要不要引用由下游 `api/grounding.py` 判定，避免同一问题在两层重复报错。

---

## 文档解析加速（Rust 扩展）

PDF 与 Excel 的文本抽取由 `native/` 下的 Rust 扩展提供，经 PyO3 编译成进程内模块 `_ragnative`。

| 场景 | 纯 Python | Rust 扩展 | 提升 |
|---|---|---|---|
| 财报 PDF（0.2MB / 11 页） | 0.31~0.45s | 0.03s | **10~15x** |
| 行业报告 PDF（2~15MB） | 0.4~1.7s | 0.08~0.32s | **2~6x** |
| 全部 17 份样例（129MB） | 30.4s | 5.0s | **6.1x** |
| Excel（0.9MB × 4） | 10~11ms | 0.8ms | **约 12x** |

数据由 `python native/bench.py` 在本机复现。中文抽取质量与 pdfplumber 对齐（同一文件汉字数完全一致，有测试守着）。

### 构建

```bash
pip install maturin
cd native
maturin build --release --out dist
pip install dist/*.whl
```

需要 rustc ≥ 1.88，`native/rust-toolchain.toml` 已固定版本，无需改动全局工具链。

### 回退机制

扩展是**可选加速**，不是必需依赖。以下情况会自动回到纯 Python（pdfplumber / pandas），服务不受影响：

- 未安装扩展（`import _ragnative` 失败）
- 抽取抛错或内容过少（扫描件、加密 PDF）
- 显式设置 `DOC_EXTRACTOR=python` 强制回退

两处已知差异：

- **页码**：原生路径不带页码标记，回退路径会写 `[第N页]`。因此引用的位置粒度取决于实际命中的后端。
- **个别文件**：`pdf-extract` 对某些非 Identity-H 字体编码的 PDF 会失败（样例库中 2/17），这些文件走回退路径；其中一份回退耗时约 18s，是当前最慢的单项。

---

## 扫描件 OCR

有些 PDF 整页是图片（影印件、扫描报告），没有文字层，常规抽取只能得到 0 字符。这类文件会走 OCR，识别结果带 `[第N页]` 标记，因此引用可以落到具体页码。

两个后端，自动选择、失败降级：

| 后端 | 说明 | 实测速度 | 依赖 |
|---|---|---|---|
| `glm` | **GLM-OCR**（智谱 0.9B 多模态 OCR，MIT 协议），走 OpenAI 兼容视觉接口 | 文档标称 ~1.5s/页（4GB 显存） | 一个本地模型服务 |
| `paddle` | **PaddleOCR**（PP-OCR），纯 CPU，零服务 | 本项目实测约 20s/页（M4 CPU） | `paddlepaddle` + `paddleocr` |

GLM-OCR 的版面分析环节本身用的就是 PP-DocLayout（PaddleOCR 家族），所以两者可以理解为「语义识别 + 版面检测」的分工。

### 部署 GLM-OCR（推荐）

三种方式都通过同一个 OpenAI 兼容接口访问，只需改 `OCR_BASE_URL`：

```bash
# 方式一：Ollama（Mac / 无 GPU 最省事）
ollama pull glm-ocr
ollama serve                      # 默认 127.0.0.1:11434
# OCR_BASE_URL=http://127.0.0.1:11434/v1

# 方式二：vLLM（Linux + GPU，吞吐最高）
vllm serve zai-org/GLM-OCR --port 8080
# OCR_BASE_URL=http://127.0.0.1:8080/v1

# 方式三：SGLang
sglang serve --model zai-org/GLM-OCR --port 8080
```

### 不装模型：纯 CPU 兜底

```bash
pip install ".[ocr-paddle]"        # 或 pip install paddlepaddle paddleocr pypdfium2
# OCR_BACKEND=paddle
```

### 预计算缓存（建议）

OCR 很慢，建议提前跑一遍把结果写进缓存，在线问答直接命中：

```bash
python ocr.py knowledge/ -r                # 递归处理全部 PDF
python ocr.py path/to/scan.pdf --max-pages 44
python ocr.py knowledge/ -r --backend paddle
```

缓存键包含文件 mtime 与页数上限，文件变更会自动失效。缓存目录默认 `data/ocr/`。

> 默认只 OCR 前 `OCR_MAX_PAGES=10` 页，避免单次请求被整本扫描件拖住。需要全文检索时用上面的 CLI 预计算。

---

## 配置

| 变量 | 说明 | 默认 |
|---|---|---|
| `API_HOST` / `API_PORT` | 监听地址 | `0.0.0.0` / `8000` |
| `API_DATA_DIR` | 运行数据目录（SQLite、缓存） | `./data` |
| `API_INDEX_DIR` | 索引产物目录 | `./data/index` |
| `API_DEFAULT_KNOWLEDGE_PATH` | 知识库根目录 | `./knowledge` |
| `API_KEY` | 服务访问密钥 | 空 |
| `API_REQUIRE_AUTH` | 是否强制鉴权 | 有 `API_KEY` 时为 `true` |
| `LLM_MODEL` | 模型名称 | `qwen3-max-2026-01-23` |
| `LLM_BASE_URL` | OpenAI 兼容接口 | DashScope 兼容端点 |
| `LLM_API_KEY` | 大模型密钥 | 无（缺失即启动失败） |
| `API_ALLOW_NO_LLM` | 允许无 LLM 启动（问答会降级） | `false` |
| `DOC_EXTRACTOR` | 文档解析后端：`auto` / `python` | `auto` |
| `LLM_MAX_TOKENS` | 输出上限，推理模型建议留空由服务端决定 | 空 |
| `OCR_BACKEND` | OCR 后端：`auto` / `glm` / `paddle` / `none` | `auto` |
| `OCR_BASE_URL` | GLM-OCR 的 OpenAI 兼容地址 | `http://127.0.0.1:11434/v1` |
| `OCR_MODEL` | 模型名 | `glm-ocr` |
| `OCR_MAX_PAGES` | 单次最多 OCR 页数 | `10` |
| `OCR_CACHE_DIR` | OCR 结果缓存目录 | `./data/ocr` |
| `MINIO_ENDPOINT` / `MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY` | 对象存储（可选） | `127.0.0.1:9000` / `minioadmin` |

---

## 测试

```bash
pip install pytest
python -m pytest tests -q
```

覆盖：鉴权、路径穿越、索引落盘位置、引用校验、启动配置校验。

---

## 已知限制

这些是当前实现的边界，不是待修 bug：

- **纯词法检索**：关键词 + 中文 n-gram 匹配，没有向量召回。问法和原文用词差异较大时命中率会下降。
- **同步生成**：一次提问阻塞到生成结束，长问题需要调大客户端超时。
- **单知识库**：服务启动时绑定一个默认知识库，暂不支持多租户。
- **PDF 页码粒度**：走 `pdftotext` 时引用位置是"行号"；走 `pdfplumber` 回退路径才有页码标记。
- **无缓存**：同一文件每次提问都会重新抽取文本。
- **扫描件 OCR 有页数上限**：默认只处理前 10 页，且 PaddleOCR 在 CPU 上约 20 秒/页，整本扫描件建议先用 `python ocr.py` 预计算，或部署 GLM-OCR。
- **结构化引用依赖模型遵循格式**：模型改用纯文本回答时，摘录级校验自动失效，只保留文件存在性校验。
- **引用未随接口返回**：`citations` 目前只用于内部校验，接口响应只有 `answer` 文本（其中的来源标注由模型写在正文里）。

---

## 许可

仅用于演示与学习。示例知识库内容来自公开报告与模拟数据。
