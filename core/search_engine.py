import os
import re
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path
from datetime import datetime

from models.request_models import SearchMode, FileType
from utils.logger import logger
from utils.config import Config


class BaseSearchEngine:
    """检索引擎基类"""
    
    def __init__(self, knowledge_base_path: str):
        self.knowledge_base_path = knowledge_base_path
        self.max_iterations = Config.MAX_SEARCH_ITERATIONS
        
    def search(self, query: str, **kwargs) -> Dict[str, Any]:
        """执行搜索"""
        raise NotImplementedError


class HierarchicalSearchEngine(BaseSearchEngine):
    """分层检索引擎 - 实现 RAG Skill 的核心逻辑"""
    
    def __init__(self, knowledge_base_path: str):
        super().__init__(knowledge_base_path)
        self.search_history = []
        
    def search(self, query: str, 
               search_mode: SearchMode = SearchMode.AUTO,
               file_types: Optional[List[FileType]] = None,
               keywords: Optional[List[str]] = None,
               max_iterations: int = 5) -> Dict[str, Any]:
        """执行分层搜索"""
        
        start_time = datetime.now()
        
        # 提取关键词
        extracted_keywords = self._extract_keywords(query, keywords)
        
        # 初始化搜索结果
        results = {
            "query": query,
            "keywords_used": extracted_keywords,
            "search_mode": search_mode.value,
            "iterations": 0,
            "total_files_searched": 0,
            "sources": [],
            "confidence": 0.0
        }
        
        try:
            # 1. 分层索引导航
            candidate_files = self._navigate_hierarchical_structure(query, extracted_keywords)
            
            # 2. 过滤文件类型
            if file_types and FileType.ALL not in file_types:
                candidate_files = self._filter_by_file_type(candidate_files, file_types)
            
            # 3. 多轮迭代检索
            answer, sources, iterations = self._iterative_search(
                candidate_files, query, extracted_keywords, max_iterations, search_mode
            )
            
            # 4. 组织结果
            results.update({
                "answer": answer,
                "sources": sources,
                "iterations": iterations,
                "total_files_searched": len(candidate_files),
                "confidence": self._calculate_confidence(sources, iterations)
            })
            
        except Exception as e:
            logger.error(f"搜索失败: {str(e)}")
            results["answer"] = f"搜索过程中出现错误: {str(e)}"
            results["confidence"] = 0.0
        
        # 计算搜索时间
        search_time = (datetime.now() - start_time).total_seconds()
        results["search_time"] = search_time
        
        logger.info(f"搜索完成: {query} (耗时: {search_time:.2f}s)")
        
        return results
    
    def _extract_keywords(self, query: str, custom_keywords: Optional[List[str]] = None) -> List[str]:
        """提取关键词"""
        keywords = []
        
        # 添加自定义关键词
        if custom_keywords:
            keywords.extend(custom_keywords)
        
        # 从查询中提取关键词
        # 移除标点符号，分割单词
        clean_query = re.sub(r'[^\w\s]', ' ', query)
        words = clean_query.split()
        
        # 过滤停用词，保留有意义的词
        stop_words = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这', '那', '他', '她', '它'}
        
        for word in words:
            if len(word) > 1 and word not in stop_words:
                keywords.append(word)
        
        # 去重
        return list(set(keywords))
    
    def _navigate_hierarchical_structure(self, query: str, keywords: List[str]) -> List[str]:
        """分层索引导航"""
        candidate_files = []
        
        try:
            # 检查根目录的 data_structure.md
            root_structure_path = os.path.join(self.knowledge_base_path, "data_structure.md")
            if os.path.exists(root_structure_path):
                root_info = self._read_data_structure(root_structure_path)
                
                # 根据查询和关键词选择相关目录
                relevant_dirs = self._select_relevant_directories(root_info, query, keywords)
                
                # 递归探索相关目录
                for dir_name in relevant_dirs:
                    dir_path = os.path.join(self.knowledge_base_path, dir_name)
                    if os.path.isdir(dir_path):
                        candidate_files.extend(self._explore_directory(dir_path, query, keywords))
            else:
                # 如果没有 data_structure.md，直接遍历目录
                candidate_files = self._explore_directory(self.knowledge_base_path, query, keywords)
                
        except Exception as e:
            logger.error(f"目录导航失败: {str(e)}")
            # 降级处理：直接获取所有文件
            candidate_files = self._get_all_files(self.knowledge_base_path)
        
        return candidate_files
    
    def _read_data_structure(self, structure_path: str) -> Dict[str, Any]:
        """读取 data_structure.md 文件"""
        try:
            with open(structure_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 解析目录结构信息
            # 这里简化处理，实际应该解析 Markdown 结构
            lines = content.split('\n')
            
            structure_info = {
                "description": "",
                "directories": [],
                "files": []
            }
            
            current_section = None
            for line in lines:
                line = line.strip()
                if line.startswith('#'):
                    current_section = line.replace('#', '').strip()
                elif line and current_section:
                    if current_section == "用途":
                        structure_info["description"] = line
                    elif current_section == "文件说明":
                        if '-' in line:
                            file_info = line.split('-', 1)[1].strip()
                            structure_info["files"].append(file_info)
                    elif current_section == "子目录":
                        if '-' in line:
                            dir_info = line.split('-', 1)[1].strip()
                            structure_info["directories"].append(dir_info)
            
            return structure_info
            
        except Exception as e:
            logger.error(f"读取目录结构失败 {structure_path}: {str(e)}")
            return {"description": "", "directories": [], "files": []}
    
    def _select_relevant_directories(self, structure_info: Dict[str, Any], 
                                    query: str, keywords: List[str]) -> List[str]:
        """选择相关目录"""
        relevant_dirs = []
        
        # 基于关键词匹配目录描述
        for dir_info in structure_info.get("directories", []):
            dir_name = dir_info.split()[0] if ' ' in dir_info else dir_info
            
            # 检查目录名或描述是否包含关键词
            dir_text = f"{dir_name} {structure_info.get('description', '')}".lower()
            
            for keyword in keywords:
                if keyword.lower() in dir_text:
                    relevant_dirs.append(dir_name)
                    break
        
        # 如果没有匹配的目录，返回所有目录
        if not relevant_dirs and structure_info.get("directories"):
            relevant_dirs = [d.split()[0] if ' ' in d else d 
                           for d in structure_info["directories"]]
        
        return relevant_dirs
    
    def _explore_directory(self, dir_path: str, query: str, keywords: List[str]) -> List[str]:
        """探索目录"""
        files = []
        
        try:
            # 检查当前目录的 data_structure.md
            structure_path = os.path.join(dir_path, "data_structure.md")
            if os.path.exists(structure_path):
                structure_info = self._read_data_structure(structure_path)
                
                # 添加当前目录的文件
                for file_info in structure_info.get("files", []):
                    file_name = file_info.split()[0] if ' ' in file_info else file_info
                    file_path = os.path.join(dir_path, file_name)
                    if os.path.exists(file_path):
                        files.append(file_path)
                
                # 递归探索子目录
                for dir_info in structure_info.get("directories", []):
                    dir_name = dir_info.split()[0] if ' ' in dir_info else dir_info
                    subdir_path = os.path.join(dir_path, dir_name)
                    if os.path.isdir(subdir_path):
                        files.extend(self._explore_directory(subdir_path, query, keywords))
            else:
                # 如果没有 data_structure.md，直接获取所有文件
                files = self._get_all_files(dir_path)
                
        except Exception as e:
            logger.error(f"探索目录失败 {dir_path}: {str(e)}")
            files = self._get_all_files(dir_path)
        
        return files
    
    def _get_all_files(self, dir_path: str) -> List[str]:
        """获取目录下所有支持的文件"""
        files = []
        
        try:
            for root, _, filenames in os.walk(dir_path):
                for filename in filenames:
                    file_ext = Path(filename).suffix.lower()
                    if file_ext in Config.get_allowed_extensions():
                        files.append(os.path.join(root, filename))
        except Exception as e:
            logger.error(f"获取文件列表失败 {dir_path}: {str(e)}")
        
        return files
    
    def _filter_by_file_type(self, files: List[str], file_types: List[FileType]) -> List[str]:
        """按文件类型过滤"""
        filtered_files = []
        
        ext_mapping = {
            FileType.PDF: ['.pdf'],
            FileType.EXCEL: ['.xlsx', '.xls'],
            FileType.MARKDOWN: ['.md'],
            FileType.TEXT: ['.txt', '.csv', '.json']
        }
        
        allowed_exts = []
        for ft in file_types:
            if ft in ext_mapping:
                allowed_exts.extend(ext_mapping[ft])
        
        for file_path in files:
            file_ext = Path(file_path).suffix.lower()
            if file_ext in allowed_exts:
                filtered_files.append(file_path)
        
        return filtered_files
    
    def _iterative_search(self, candidate_files: List[str], query: str, 
                         keywords: List[str], max_iterations: int,
                         search_mode: SearchMode) -> Tuple[str, List[Dict[str, Any]], int]:
        """多轮迭代检索"""
        sources = []
        iterations = 0
        
        # 根据搜索模式调整策略
        if search_mode == SearchMode.FAST:
            max_iterations = min(max_iterations, 2)
        elif search_mode == SearchMode.DEEP:
            max_iterations = min(max_iterations, 8)
        
        # 多轮检索
        for iteration in range(max_iterations):
            iterations = iteration + 1
            
            # 选择本轮要检索的文件
            files_to_search = self._select_files_for_iteration(candidate_files, sources, iteration)
            
            if not files_to_search:
                break
            
            # 执行检索
            new_sources = self._search_files(files_to_search, query, keywords, iteration)
            sources.extend(new_sources)
            
            # 检查是否找到足够信息
            if self._has_sufficient_information(sources, query):
                break
        
        # 生成答案
        answer = self._generate_answer(sources, query)
        
        return answer, sources, iterations
    
    def _select_files_for_iteration(self, candidate_files: List[str], 
                                  existing_sources: List[Dict[str, Any]], 
                                  iteration: int) -> List[str]:
        """选择本轮要检索的文件"""
        # 第一轮：选择最相关的文件
        if iteration == 0:
            return candidate_files[:5]  # 限制数量
        
        # 后续轮次：选择未充分检索的文件
        searched_files = {s["file_path"] for s in existing_sources}
        remaining_files = [f for f in candidate_files if f not in searched_files]
        
        return remaining_files[:3]  # 限制数量
    
    def _search_files(self, files: List[str], query: str, keywords: List[str], 
                     iteration: int) -> List[Dict[str, Any]]:
        """搜索文件"""
        sources = []
        
        for file_path in files:
            try:
                file_ext = Path(file_path).suffix.lower()
                
                if file_ext == '.pdf':
                    source = self._search_pdf(file_path, query, keywords)
                elif file_ext in ['.xlsx', '.xls']:
                    source = self._search_excel(file_path, query, keywords)
                else:
                    source = self._search_text(file_path, query, keywords)
                
                if source:
                    sources.append(source)
                    
            except Exception as e:
                logger.error(f"文件搜索失败 {file_path}: {str(e)}")
        
        return sources
    
    def _search_pdf(self, file_path: str, query: str, keywords: List[str]) -> Optional[Dict[str, Any]]:
        """搜索 PDF 文件"""
        # 这里应该调用 PDF 处理器
        # 简化实现：模拟搜索
        return {
            "file_path": file_path,
            "file_type": "pdf",
            "page_number": 1,
            "line_range": "10-25",
            "content_preview": f"关于 {query} 的相关内容...",
            "relevance_score": 0.8
        }
    
    def _search_excel(self, file_path: str, query: str, keywords: List[str]) -> Optional[Dict[str, Any]]:
        """搜索 Excel 文件"""
        # 这里应该调用 Excel 处理器
        # 简化实现：模拟搜索
        return {
            "file_path": file_path,
            "file_type": "excel",
            "sheet_name": "Sheet1",
            "content_preview": f"包含 {query} 相关数据的表格...",
            "relevance_score": 0.7
        }
    
    def _search_text(self, file_path: str, query: str, keywords: List[str]) -> Optional[Dict[str, Any]]:
        """搜索文本文件"""
        try:
            # 读取文件内容进行关键词匹配
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 简化实现：检查是否包含关键词
            content_lower = content.lower()
            query_lower = query.lower()
            
            relevance = 0.0
            for keyword in keywords:
                if keyword.lower() in content_lower:
                    relevance += 0.2
            
            if relevance > 0:
                # 提取预览内容
                preview = content[:200] + "..." if len(content) > 200 else content
                
                return {
                    "file_path": file_path,
                    "file_type": "text",
                    "line_range": "1-10",
                    "content_preview": preview,
                    "relevance_score": min(relevance, 1.0)
                }
                
        except Exception as e:
            logger.error(f"文本文件搜索失败 {file_path}: {str(e)}")
        
        return None
    
    def _has_sufficient_information(self, sources: List[Dict[str, Any]], query: str) -> bool:
        """检查是否找到足够信息"""
        if not sources:
            return False
        
        # 基于相关性分数判断
        total_relevance = 0
        for s in sources:
            if hasattr(s, 'relevance_score'):  # 如果是 SourceInfo 对象
                total_relevance += s.relevance_score
            else:  # 如果是字典
                total_relevance += s.get("relevance_score", 0)
        
        avg_relevance = total_relevance / len(sources)
        
        return avg_relevance >= 0.6
    
    def _calculate_confidence(self, sources: List[Dict[str, Any]], iterations: int) -> float:
        """计算置信度"""
        if not sources:
            return 0.0
        
        # 基于相关性分数和迭代次数计算
        total_relevance = 0
        for s in sources:
            if hasattr(s, 'relevance_score'):  # 如果是 SourceInfo 对象
                total_relevance += s.relevance_score
            else:  # 如果是字典
                total_relevance += s.get("relevance_score", 0)
        
        avg_relevance = total_relevance / len(sources)
        
        # 迭代次数越多，置信度越低（说明搜索困难）
        iteration_factor = max(0, 1.0 - (iterations - 1) * 0.1)
        
        return min(avg_relevance * iteration_factor, 1.0)
    
    def _generate_answer(self, sources: List[Dict[str, Any]], query: str) -> str:
        """生成答案"""
        if not sources:
            return f"在知识库中未找到关于'{query}'的相关信息。"
        
        # 基于来源信息生成答案
        answer_parts = [f"关于'{query}'，根据知识库检索结果："]
        
        for i, source in enumerate(sources[:3], 1):  # 限制使用前3个来源
            # 处理字典和对象两种格式
            if hasattr(source, 'file_path'):  # 如果是 SourceInfo 对象
                file_path = source.file_path
                content_preview = source.content_preview
            else:  # 如果是字典
                file_path = source.get("file_path", "未知文件")
                content_preview = source.get("content_preview", "")
            
            file_name = Path(file_path).name
            preview = content_preview
            
            answer_parts.append(f"{i}. 文件《{file_name}》中提到：{preview}")
        
        answer_parts.append("\n以上是基于知识库检索得到的信息。")
        
        return "\n".join(answer_parts)


class SearchEngineFactory:
    """检索引擎工厂"""
    
    @staticmethod
    def create_engine(search_mode: SearchMode, knowledge_base_path: str) -> BaseSearchEngine:
        """创建检索引擎"""
        if search_mode in [SearchMode.AUTO, SearchMode.DEEP, SearchMode.PRECISE]:
            return HierarchicalSearchEngine(knowledge_base_path)
        elif search_mode == SearchMode.FAST:
            # 可以创建快速检索引擎
            return HierarchicalSearchEngine(knowledge_base_path)
        else:
            return HierarchicalSearchEngine(knowledge_base_path)