import os
import openai
import json
from typing import Optional, Dict, Any, List

from utils.logger import logger
from utils.config import Config


class RAGLLMClient:
    """RAG 专用大模型客户端，基于 OpenAI 兼容 API"""

    def __init__(self,
                 model: Optional[str] = None,
                 base_url: Optional[str] = None,
                 api_key: Optional[str] = None,
                 test_on_init: bool = True):
        """初始化 RAG LLM 客户端
        
        Args:
            model: 模型名称
            base_url: 基础 URL
            api_key: API 密钥
            test_on_init: 是否在初始化时进行测试调用
        """
        self.model = model or Config.LLM_MODEL
        self.base_url = base_url or Config.LLM_BASE_URL
        self.api_key = api_key or Config.LLM_API_KEY
        self.client = self._initialize_client()
        
        # 在初始化时进行测试调用
        if test_on_init and self.client:
            self._test_connection()

    def _initialize_client(self):
        """初始化 LLM 客户端"""
        try:
            if not self.api_key:
                logger.warning("未设置 LLM API 密钥，大模型功能将不可用")
                return None
                
            client = openai.OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
            logger.info(f"LLM 客户端初始化成功 - 模型: {self.model}")
            return client
        except Exception as e:
            logger.error(f"初始化 LLM 客户端时出错: {e}")
            return None

    def _test_connection(self):
        """测试大模型连接"""
        logger.info("正在测试大模型连接...")
        
        try:
            # 简单的测试调用
            test_prompt = "请回复 'Hello, RAG API!'"
            response = self.call_llm(test_prompt)
            
            if response:
                logger.info(f"✅ 大模型连接测试成功")
                logger.debug(f"模型响应: {response}")
                return True
            else:
                logger.error("❌ 大模型连接测试失败: 无响应")
                return False
                
        except Exception as e:
            logger.error(f"❌ 大模型连接测试失败: {e}")
            return False

    def call_llm(self, 
                 prompt: str, 
                 system_prompt: Optional[str] = None,
                 temperature: float = 0.1,
                 max_tokens: int = 2000) -> Optional[str]:
        """调用大模型
        
        Args:
            prompt: 用户提示词
            system_prompt: 系统提示词
            temperature: 温度参数
            max_tokens: 最大 token 数
            
        Returns:
            大模型的响应
        """
        if not self.client:
            logger.warning("LLM 客户端未初始化，无法调用大模型")
            return None

        try:
            messages = []
            
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            
            messages.append({
                "role": "user",
                "content": prompt
            })
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            result = response.choices[0].message.content
            logger.debug(f"LLM 调用成功 - 输入长度: {len(prompt)}, 输出长度: {len(result)}")
            return result
            
        except Exception as e:
            logger.error(f"调用大模型时出错: {e}")
            return None

    def enhance_query(self, query: str) -> Dict[str, Any]:
        """使用大模型增强查询理解
        
        Args:
            query: 原始查询
            
        Returns:
            增强后的查询信息
        """
        system_prompt = """你是一个专业的查询理解助手。请分析用户的查询，提取关键信息并生成相关的搜索关键词。

请返回 JSON 格式：
{
    "enhanced_query": "优化后的查询语句",
    "keywords": ["关键词1", "关键词2", ...],
    "file_types": ["pdf", "excel", "markdown"],
    "search_strategy": "fast|deep|precise"
}"""
        
        prompt = f"""请分析以下查询："{query}"

请提供：
1. 优化后的查询语句
2. 相关的搜索关键词
3. 可能包含答案的文件类型
4. 推荐的搜索策略"""
        
        response = self.call_llm(prompt, system_prompt)
        
        if response:
            try:
                return json.loads(response)
            except json.JSONDecodeError:
                logger.warning("LLM 返回非 JSON 格式，使用默认处理")
        
        # 默认处理
        return {
            "enhanced_query": query,
            "keywords": self._extract_keywords_simple(query),
            "file_types": ["all"],
            "search_strategy": "auto"
        }

    def generate_answer(self, 
                       query: str, 
                       context: List[Dict[str, Any]]) -> str:
        """基于检索到的上下文生成答案
        
        Args:
            query: 原始查询
            context: 检索到的上下文列表
            
        Returns:
            生成的答案
        """
        system_prompt = """你是一个专业的问答助手。请基于提供的上下文信息，准确回答用户的问题。

要求：
1. 答案必须基于提供的上下文
2. 如果上下文不足以回答问题，请明确说明
3. 答案要简洁明了
4. 引用具体的来源信息"""
        
        # 格式化上下文
        formatted_context = self._format_context(context)
        
        prompt = f"""用户问题：{query}

相关上下文：
{formatted_context}

请基于以上上下文回答用户问题。"""
        
        response = self.call_llm(prompt, system_prompt, temperature=0.3)
        
        if response:
            return response
        else:
            return "抱歉，基于当前知识库无法回答这个问题。"

    def expand_keywords(self, query: str, existing_keywords: List[str]) -> List[str]:
        """使用大模型扩展关键词
        
        Args:
            query: 查询语句
            existing_keywords: 已有关键词
            
        Returns:
            扩展后的关键词列表
        """
        system_prompt = """你是一个关键词扩展助手。请为给定的查询生成相关的搜索关键词。

请返回 JSON 格式：
{
    "expanded_keywords": ["关键词1", "关键词2", ...]
}"""
        
        prompt = f"""查询：{query}
已有关键词：{existing_keywords}

请生成更多相关的搜索关键词："""
        
        response = self.call_llm(prompt, system_prompt)
        
        if response:
            try:
                result = json.loads(response)
                return result.get("expanded_keywords", existing_keywords)
            except json.JSONDecodeError:
                pass
        
        return existing_keywords

    def _format_context(self, context: List[Dict[str, Any]]) -> str:
        """格式化上下文信息"""
        formatted = []
        
        for i, item in enumerate(context, 1):
            # 处理字典和对象两种格式
            if hasattr(item, 'file_path'):  # 如果是 SourceInfo 对象
                file_path = item.file_path
                page_number = item.page_number
                line_range = item.line_range
                content_preview = item.content_preview
            else:  # 如果是字典
                file_path = item.get('file_path', '未知文件')
                page_number = item.get('page_number')
                line_range = item.get('line_range')
                content_preview = item.get('content_preview', '')
            
            source_info = f"来源 {i}: {file_path}"
            if page_number:
                source_info += f" 第{page_number}页"
            if line_range:
                source_info += f" 行{line_range}"
            
            content = content_preview
            formatted.append(f"{source_info}\n{content}")
        
        return "\n\n".join(formatted)

    def _extract_keywords_simple(self, query: str) -> List[str]:
        """简单关键词提取（备用方法）"""
        # 移除标点符号，分割单词
        import re
        clean_query = re.sub(r'[^\w\s]', ' ', query)
        words = clean_query.split()
        
        # 过滤停用词
        stop_words = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个'}
        
        keywords = []
        for word in words:
            if len(word) > 1 and word not in stop_words:
                keywords.append(word)
        
        return list(set(keywords))

    def is_available(self) -> bool:
        """检查大模型是否可用"""
        return self.client is not None


# 全局 LLM 客户端实例
_llm_client = None

def get_llm_client() -> RAGLLMClient:
    """获取全局 LLM 客户端实例"""
    global _llm_client
    
    if _llm_client is None:
        _llm_client = RAGLLMClient()
    
    return _llm_client