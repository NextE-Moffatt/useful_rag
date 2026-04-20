import os
import subprocess
import tempfile
import json
from typing import Dict, List, Optional, Any
from datetime import datetime
from pathlib import Path

from models.request_models import SearchRequest, SearchMode
from models.response_models import SearchResponse, SourceInfo
from utils.logger import logger
from utils.config import Config
from core.llm_client import get_llm_client, RAGLLMClient


class RAGSkillWrapper:
    """RAG Skill 调用封装类"""
    
    def __init__(self):
        self.skill_path = self._find_skill_path()
        self.references_path = os.path.join(self.skill_path, "references")
        self.llm_client = get_llm_client() if Config.LLM_ENABLED else None
        
        logger.info(f"RAG Skill 路径: {self.skill_path}")
        if self.llm_client and self.llm_client.is_available():
            logger.info("大模型客户端已启用")
        else:
            logger.info("大模型客户端未启用，使用模拟模式")
    
    def _find_skill_path(self) -> str:
        """查找 RAG Skill 路径"""
        # 尝试多个可能的路径
        possible_paths = [
            "./skills/rag-skill",
            "./.agent/skills/rag-skill",
            "../.agent/skills/rag-skill",
            "../../.agent/skills/rag-skill",
            "./rag-skill/.agent/skills/rag-skill"
        ]
        
        for path in possible_paths:
            if os.path.exists(path) and os.path.exists(os.path.join(path, "SKILL.md")):
                return path
        
        raise FileNotFoundError("未找到 RAG Skill 目录")
    
    def _prepare_search_context(self, request: SearchRequest) -> Dict[str, Any]:
        """准备搜索上下文"""
        knowledge_path = request.knowledge_base_path or Config.DEFAULT_KNOWLEDGE_PATH
        
        if not Config.validate_knowledge_path(knowledge_path):
            raise ValueError(f"无效的知识库路径: {knowledge_path}")
        
        return {
            "query": request.query,
            "knowledge_base_path": knowledge_path,
            "max_iterations": request.max_iterations,
            "file_types": [ft.value for ft in request.file_types] if request.file_types else None,
            "search_mode": request.search_mode.value,
            "keywords": request.keywords,
            "timeout": request.timeout
        }
    
    def _execute_skill_command(self, command: List[str], timeout: int = 300) -> Dict[str, Any]:
        """执行 Skill 命令"""
        try:
            logger.info(f"执行命令: {' '.join(command)}")
            
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=self.skill_path
            )
            
            if result.returncode == 0:
                try:
                    return json.loads(result.stdout)
                except json.JSONDecodeError:
                    return {"output": result.stdout}
            else:
                logger.error(f"命令执行失败: {result.stderr}")
                raise RuntimeError(f"Skill 执行失败: {result.stderr}")
                
        except subprocess.TimeoutExpired:
            logger.error("Skill 执行超时")
            raise TimeoutError("Skill 执行超时")
        except Exception as e:
            logger.error(f"Skill 执行异常: {str(e)}")
            raise
    
    def _search_with_llm(self, request: SearchRequest, start_time: datetime) -> SearchResponse:
        """使用大模型增强的检索"""
        logger.info(f"使用大模型增强检索: {request.query}")
        
        # 1. 使用大模型增强查询理解
        enhanced_query = self.llm_client.enhance_query(request.query)
        
        # 2. 执行检索（这里可以集成实际的检索逻辑）
        sources = self._perform_retrieval(request, enhanced_query)
        
        # 3. 将 SourceInfo 对象转换为字典格式
        sources_dict = [
            {
                "file_path": source.file_path,
                "file_type": source.file_type,
                "page_number": source.page_number,
                "line_range": source.line_range,
                "content_preview": source.content_preview,
                "relevance_score": source.relevance_score
            }
            for source in sources
        ]
        
        # 4. 使用大模型生成答案
        answer = self.llm_client.generate_answer(request.query, sources_dict)
        
        # 5. 计算搜索时间
        search_time = (datetime.now() - start_time).total_seconds()
        
        return SearchResponse(
            answer=answer,
            sources=sources,
            confidence=self._calculate_confidence(sources),
            search_time=search_time,
            iterations=len(sources),
            total_files_searched=len(sources),
            keywords_used=enhanced_query.get("keywords", []),
            search_mode=enhanced_query.get("search_strategy", "auto")
        )
    
    def _search_simulated(self, request: SearchRequest, start_time: datetime) -> SearchResponse:
        """模拟检索（大模型不可用时使用）"""
        logger.info(f"使用模拟检索: {request.query}")
        
        # 准备搜索上下文
        context = self._prepare_search_context(request)
        
        # 构建 Skill 调用命令
        command = [
            "python", "-c", self._build_skill_script(context)
        ]
        
        # 执行搜索
        result = self._execute_skill_command(command, request.timeout)
        
        # 计算搜索时间
        search_time = (datetime.now() - start_time).total_seconds()
        
        # 解析结果
        return self._parse_search_result(result, search_time)
    
    def _perform_retrieval(self, request: SearchRequest, enhanced_query: Dict[str, Any]) -> List[SourceInfo]:
        """执行实际的检索逻辑"""
        # 这里可以集成实际的检索引擎
        # 目前返回模拟数据
        
        sources = []
        
        # 模拟检索结果
        sources.append(SourceInfo(
            file_path="knowledge/AI Knowledge/2026年AI Agent智能体技术发展报告.pdf",
            file_type="pdf",
            page_number=15,
            line_range="120-135",
            content_preview="AI Agent 技术在 2026 年的主要发展趋势包括自主决策能力提升、多模态交互增强、行业应用深化等...",
            relevance_score=0.85
        ))
        
        sources.append(SourceInfo(
            file_path="knowledge/AI Knowledge/OpenAI深度报告：大模型王者，引领AGI之路.pdf",
            file_type="pdf", 
            page_number=8,
            line_range="45-60",
            content_preview="大模型技术在 AI Agent 发展中的关键作用，包括自然语言理解、知识推理、任务规划等能力...",
            relevance_score=0.75
        ))
        
        return sources
    
    def _calculate_confidence(self, sources: List[SourceInfo]) -> float:
        """计算置信度"""
        if not sources:
            return 0.0
        
        # 基于相关性分数计算平均置信度
        total_score = sum(source.relevance_score for source in sources)
        return min(total_score / len(sources), 1.0)
    
    def _parse_search_result(self, result: Dict[str, Any], search_time: float) -> SearchResponse:
        """解析搜索结果"""
        sources = []
        
        if "sources" in result:
            for source in result["sources"]:
                sources.append(SourceInfo(
                    file_path=source.get("file_path", ""),
                    file_type=source.get("file_type", "unknown"),
                    page_number=source.get("page_number"),
                    line_range=source.get("line_range"),
                    content_preview=source.get("content_preview", ""),
                    relevance_score=source.get("relevance_score", 0.5)
                ))
        
        return SearchResponse(
            answer=result.get("answer", "未找到相关信息"),
            sources=sources,
            confidence=result.get("confidence", 0.0),
            search_time=search_time,
            iterations=result.get("iterations", 0),
            total_files_searched=result.get("total_files_searched", 0),
            keywords_used=result.get("keywords_used", []),
            search_mode=result.get("search_mode", "auto")
        )
    
    def search(self, request: SearchRequest) -> SearchResponse:
        """执行知识库检索"""
        start_time = datetime.now()
        
        try:
            # 如果大模型可用，使用大模型增强的检索
            if self.llm_client and self.llm_client.is_available():
                return self._search_with_llm(request, start_time)
            else:
                # 使用模拟检索
                return self._search_simulated(request, start_time)
            
        except Exception as e:
            logger.error(f"检索失败: {str(e)}")
            search_time = (datetime.now() - start_time).total_seconds()
            
            return SearchResponse(
                answer=f"检索过程中出现错误: {str(e)}",
                sources=[],
                confidence=0.0,
                search_time=search_time,
                iterations=0,
                total_files_searched=0,
                keywords_used=[],
                search_mode=request.search_mode.value
            )
    
    def _build_skill_script(self, context: Dict[str, Any]) -> str:
        """构建 Skill 调用脚本"""
        script = """
import os
import sys
import json
from pathlib import Path

# 添加 Skill 路径到 Python 路径
skill_path = Path('.').resolve()
sys.path.insert(0, str(skill_path))

# 模拟 Skill 执行环境
class MockSkillEnvironment:
    def __init__(self, context):
        self.context = context
        self.knowledge_path = context['knowledge_base_path']
        self.max_iterations = context['max_iterations']
        self.search_mode = context['search_mode']
        
    def execute_search(self):
        # 这里应该调用实际的 RAG Skill 逻辑
        # 由于 Skill 是特定于 AI 助手的，这里用模拟实现
        
        # 模拟分层索引导航
        data_structure_path = os.path.join(self.knowledge_path, 'data_structure.md')
        if os.path.exists(data_structure_path):
            # 读取目录结构
            pass
        
        # 模拟文件检索
        results = self._simulate_file_search()
        
        return {
            'answer': results['answer'],
            'sources': results['sources'],
            'confidence': results['confidence'],
            'iterations': results['iterations'],
            'total_files_searched': results['total_files_searched'],
            'keywords_used': results['keywords_used'],
            'search_mode': self.search_mode
        }
    
    def _simulate_file_search(self):
        # 模拟文件检索过程
        query = self.context['query']
        
        # 这里应该是实际的 RAG Skill 逻辑
        # 包括：分层索引、文件处理、渐进式检索等
        
        return {
            'answer': f"基于知识库检索，关于'{query}'的信息如下：模拟检索结果。实际实现需要集成 RAG Skill 的具体逻辑。",
            'sources': [
                {
                    'file_path': 'knowledge/AI Knowledge/2026年AI Agent智能体技术发展报告.pdf',
                    'file_type': 'pdf',
                    'page_number': 15,
                    'line_range': '120-135',
                    'content_preview': 'AI Agent 技术在 2026 年的主要发展趋势包括...',
                    'relevance_score': 0.85
                }
            ],
            'confidence': 0.8,
            'iterations': 3,
            'total_files_searched': 5,
            'keywords_used': ['AI Agent', '技术发展', '2026年']
        }

# 执行搜索
context = {context}
env = MockSkillEnvironment(context)
result = env.execute_search()
print(json.dumps(result, ensure_ascii=False))
""".format(context=json.dumps(context, ensure_ascii=False))
        
        return script
    
    def get_knowledge_structure(self, knowledge_path: str) -> Dict[str, Any]:
        """获取知识库结构"""
        if not Config.validate_knowledge_path(knowledge_path):
            raise ValueError(f"无效的知识库路径: {knowledge_path}")
        
        structure = {
            "knowledge_base_path": knowledge_path,
            "total_directories": 0,
            "total_files": 0,
            "file_type_distribution": {},
            "directory_tree": [],
            "generated_at": datetime.now().isoformat()
        }
        
        try:
            # 遍历知识库目录
            for root, dirs, files in os.walk(knowledge_path):
                relative_path = os.path.relpath(root, knowledge_path)
                
                # 统计文件类型
                file_types = {}
                for file in files:
                    ext = Path(file).suffix.lower()
                    file_types[ext] = file_types.get(ext, 0) + 1
                
                # 检查是否有 data_structure.md
                data_structure_available = "data_structure.md" in files
                
                structure["directory_tree"].append({
                    "path": relative_path,
                    "name": os.path.basename(root),
                    "file_count": len(files),
                    "subdirectory_count": len(dirs),
                    "data_structure_available": data_structure_available,
                    "description": self._get_directory_description(root, files)
                })
                
                structure["total_directories"] += 1
                structure["total_files"] += len(files)
                
                # 合并文件类型统计
                for ext, count in file_types.items():
                    structure["file_type_distribution"][ext] = \
                        structure["file_type_distribution"].get(ext, 0) + count
                        
        except Exception as e:
            logger.error(f"获取知识库结构失败: {str(e)}")
            raise
        
        return structure
    
    def _get_directory_description(self, directory_path: str, files: List[str]) -> Optional[str]:
        """获取目录描述"""
        data_structure_path = os.path.join(directory_path, "data_structure.md")
        
        if os.path.exists(data_structure_path):
            try:
                with open(data_structure_path, 'r', encoding='utf-8') as f:
                    content = f.read(500)  # 只读取前500字符
                    # 提取第一段描述
                    lines = content.split('\n')
                    for line in lines:
                        if line.strip() and not line.strip().startswith('#'):
                            return line.strip()
            except Exception:
                pass
        
        return None