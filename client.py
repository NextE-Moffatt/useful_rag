import httpx
import asyncio
from typing import Optional, Dict, Any, List
from datetime import datetime

from models.request_models import (
    SearchRequest, AsyncSearchRequest, FileProcessRequest,
    KnowledgeStructureRequest, RefreshIndexRequest, SearchMode, FileType
)
from models.response_models import (
    SearchResponse, AsyncSearchResponse, TaskStatusResponse,
    FileProcessResponse, KnowledgeStructureResponse, HealthResponse
)


class RAGClient:
    """RAG API 客户端"""
    
    def __init__(self, base_url: str = "http://localhost:8000", timeout: int = 300):
        """
        初始化客户端
        
        Args:
            base_url: API 服务地址
            timeout: 请求超时时间（秒）
        """
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.client = httpx.AsyncClient(timeout=timeout)
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
    
    async def close(self):
        """关闭客户端连接"""
        await self.client.aclose()
    
    async def health_check(self) -> HealthResponse:
        """健康检查"""
        response = await self.client.get(f"{self.base_url}/health")
        response.raise_for_status()
        return HealthResponse(**response.json())
    
    async def search(self, 
                    query: str,
                    knowledge_base_path: Optional[str] = None,
                    max_iterations: int = 5,
                    file_types: Optional[List[FileType]] = None,
                    search_mode: SearchMode = SearchMode.AUTO,
                    keywords: Optional[List[str]] = None,
                    timeout: Optional[int] = None) -> SearchResponse:
        """
        同步知识库检索
        
        Args:
            query: 查询问题
            knowledge_base_path: 知识库路径
            max_iterations: 最大迭代次数
            file_types: 限制的文件类型
            search_mode: 检索模式
            keywords: 自定义关键词
            timeout: 超时时间
            
        Returns:
            SearchResponse: 检索结果
        """
        request = SearchRequest(
            query=query,
            knowledge_base_path=knowledge_base_path,
            max_iterations=max_iterations,
            file_types=file_types,
            search_mode=search_mode,
            keywords=keywords,
            timeout=timeout or self.timeout
        )
        
        response = await self.client.post(
            f"{self.base_url}/search",
            json=request.dict()
        )
        response.raise_for_status()
        
        return SearchResponse(**response.json())
    
    async def async_search(self,
                          query: str,
                          knowledge_base_path: Optional[str] = None,
                          max_iterations: int = 5,
                          file_types: Optional[List[FileType]] = None,
                          search_mode: SearchMode = SearchMode.AUTO,
                          keywords: Optional[List[str]] = None,
                          timeout: Optional[int] = None,
                          callback_url: Optional[str] = None) -> AsyncSearchResponse:
        """
        异步知识库检索
        
        Args:
            query: 查询问题
            knowledge_base_path: 知识库路径
            max_iterations: 最大迭代次数
            file_types: 限制的文件类型
            search_mode: 检索模式
            keywords: 自定义关键词
            timeout: 超时时间
            callback_url: 回调URL
            
        Returns:
            AsyncSearchResponse: 异步任务信息
        """
        request = AsyncSearchRequest(
            query=query,
            knowledge_base_path=knowledge_base_path,
            max_iterations=max_iterations,
            file_types=file_types,
            search_mode=search_mode,
            keywords=keywords,
            timeout=timeout or self.timeout,
            callback_url=callback_url
        )
        
        response = await self.client.post(
            f"{self.base_url}/search/async",
            json=request.dict()
        )
        response.raise_for_status()
        
        return AsyncSearchResponse(**response.json())
    
    async def get_task_status(self, task_id: str) -> TaskStatusResponse:
        """
        获取异步任务状态
        
        Args:
            task_id: 任务ID
            
        Returns:
            TaskStatusResponse: 任务状态
        """
        response = await self.client.get(f"{self.base_url}/search/async/{task_id}")
        response.raise_for_status()
        
        return TaskStatusResponse(**response.json())
    
    async def wait_for_task_completion(self, task_id: str, 
                                      poll_interval: float = 2.0,
                                      timeout: Optional[float] = None) -> TaskStatusResponse:
        """
        等待异步任务完成
        
        Args:
            task_id: 任务ID
            poll_interval: 轮询间隔（秒）
            timeout: 超时时间（秒）
            
        Returns:
            TaskStatusResponse: 最终任务状态
        """
        start_time = asyncio.get_event_loop().time()
        
        while True:
            task_status = await self.get_task_status(task_id)
            
            if task_status.status in ["completed", "failed"]:
                return task_status
            
            # 检查超时
            if timeout and (asyncio.get_event_loop().time() - start_time) > timeout:
                raise TimeoutError(f"任务等待超时: {timeout}秒")
            
            # 等待下一次轮询
            await asyncio.sleep(poll_interval)
    
    async def get_knowledge_structure(self, 
                                     knowledge_base_path: Optional[str] = None,
                                     max_depth: int = 3) -> KnowledgeStructureResponse:
        """
        获取知识库结构
        
        Args:
            knowledge_base_path: 知识库路径
            max_depth: 最大目录深度
            
        Returns:
            KnowledgeStructureResponse: 知识库结构
        """
        request = KnowledgeStructureRequest(
            knowledge_base_path=knowledge_base_path,
            max_depth=max_depth
        )
        
        response = await self.client.post(
            f"{self.base_url}/knowledge/structure",
            json=request.dict()
        )
        response.raise_for_status()
        
        return KnowledgeStructureResponse(**response.json())
    
    async def refresh_knowledge_index(self, 
                                     knowledge_base_path: Optional[str] = None,
                                     force_refresh: bool = False) -> Dict[str, Any]:
        """
        刷新知识库索引
        
        Args:
            knowledge_base_path: 知识库路径
            force_refresh: 是否强制刷新
            
        Returns:
            Dict: 刷新结果
        """
        request = RefreshIndexRequest(
            knowledge_base_path=knowledge_base_path,
            force_refresh=force_refresh
        )
        
        response = await self.client.post(
            f"{self.base_url}/knowledge/refresh",
            json=request.dict()
        )
        response.raise_for_status()
        
        return response.json()
    
    async def process_file(self, 
                          file_path: str,
                          process_type: str = "extract_text") -> FileProcessResponse:
        """
        处理单个文件
        
        Args:
            file_path: 文件路径
            process_type: 处理类型
            
        Returns:
            FileProcessResponse: 处理结果
        """
        request = FileProcessRequest(
            file_path=file_path,
            process_type=process_type
        )
        
        response = await self.client.post(
            f"{self.base_url}/files/process",
            json=request.dict()
        )
        response.raise_for_status()
        
        return FileProcessResponse(**response.json())
    
    async def get_file_content(self, 
                              file_path: str,
                              offset: int = 0,
                              limit: int = 200) -> Dict[str, Any]:
        """
        获取文件内容（局部读取）
        
        Args:
            file_path: 文件路径
            offset: 起始偏移
            limit: 读取行数
            
        Returns:
            Dict: 文件内容
        """
        params = {"offset": offset, "limit": limit}
        
        response = await self.client.get(
            f"{self.base_url}/files/{file_path}/content",
            params=params
        )
        response.raise_for_status()
        
        return response.json()


class SyncRAGClient:
    """同步 RAG API 客户端"""
    
    def __init__(self, base_url: str = "http://localhost:8000", timeout: int = 300):
        """
        初始化同步客户端
        
        Args:
            base_url: API 服务地址
            timeout: 请求超时时间（秒）
        """
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.client = httpx.Client(timeout=timeout)
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
    
    def close(self):
        """关闭客户端连接"""
        self.client.close()
    
    def health_check(self) -> HealthResponse:
        """健康检查"""
        response = self.client.get(f"{self.base_url}/health")
        response.raise_for_status()
        return HealthResponse(**response.json())
    
    def search(self, 
               query: str,
               knowledge_base_path: Optional[str] = None,
               max_iterations: int = 5,
               file_types: Optional[List[FileType]] = None,
               search_mode: SearchMode = SearchMode.AUTO,
               keywords: Optional[List[str]] = None,
               timeout: Optional[int] = None) -> SearchResponse:
        """
        同步知识库检索
        
        Args:
            query: 查询问题
            knowledge_base_path: 知识库路径
            max_iterations: 最大迭代次数
            file_types: 限制的文件类型
            search_mode: 检索模式
            keywords: 自定义关键词
            timeout: 超时时间
            
        Returns:
            SearchResponse: 检索结果
        """
        request = SearchRequest(
            query=query,
            knowledge_base_path=knowledge_base_path,
            max_iterations=max_iterations,
            file_types=file_types,
            search_mode=search_mode,
            keywords=keywords,
            timeout=timeout or self.timeout
        )
        
        response = self.client.post(
            f"{self.base_url}/search",
            json=request.dict()
        )
        response.raise_for_status()
        
        return SearchResponse(**response.json())
    
    def get_knowledge_structure(self, 
                               knowledge_base_path: Optional[str] = None,
                               max_depth: int = 3) -> KnowledgeStructureResponse:
        """
        获取知识库结构
        
        Args:
            knowledge_base_path: 知识库路径
            max_depth: 最大目录深度
            
        Returns:
            KnowledgeStructureResponse: 知识库结构
        """
        request = KnowledgeStructureRequest(
            knowledge_base_path=knowledge_base_path,
            max_depth=max_depth
        )
        
        response = self.client.post(
            f"{self.base_url}/knowledge/structure",
            json=request.dict()
        )
        response.raise_for_status()
        
        return KnowledgeStructureResponse(**response.json())
    
    def process_file(self, 
                    file_path: str,
                    process_type: str = "extract_text") -> FileProcessResponse:
        """
        处理单个文件
        
        Args:
            file_path: 文件路径
            process_type: 处理类型
            
        Returns:
            FileProcessResponse: 处理结果
        """
        request = FileProcessRequest(
            file_path=file_path,
            process_type=process_type
        )
        
        response = self.client.post(
            f"{self.base_url}/files/process",
            json=request.dict()
        )
        response.raise_for_status()
        
        return FileProcessResponse(**response.json())
    
    def get_file_content(self, 
                        file_path: str,
                        offset: int = 0,
                        limit: int = 200) -> Dict[str, Any]:
        """
        获取文件内容（局部读取）
        
        Args:
            file_path: 文件路径
            offset: 起始偏移
            limit: 读取行数
            
        Returns:
            Dict: 文件内容
        """
        params = {"offset": offset, "limit": limit}
        
        response = self.client.get(
            f"{self.base_url}/files/{file_path}/content",
            params=params
        )
        response.raise_for_status()
        
        return response.json()


# 使用示例
async def example_usage():
    """使用示例"""
    
    # 异步客户端使用
    async with RAGClient("http://localhost:8000") as client:
        
        # 健康检查
        health = await client.health_check()
        print(f"服务状态: {health.status}")
        
        # 同步检索
        response = await client.search(
            query="2026年AI Agent技术有哪些关键发展趋势？",
            knowledge_base_path="./knowledge",
            search_mode=SearchMode.DEEP
        )
        
        print(f"答案: {response.answer}")
        print(f"置信度: {response.confidence:.2f}")
        print(f"来源文件: {[s.file_path for s in response.sources]}")
        
        # 获取知识库结构
        structure = await client.get_knowledge_structure("./knowledge")
        print(f"知识库包含 {structure.total_files} 个文件")


if __name__ == "__main__":
    # 同步客户端使用示例
    with SyncRAGClient("http://localhost:8000") as client:
        
        # 健康检查
        health = client.health_check()
        print(f"服务状态: {health.status}")
        
        # 同步检索
        response = client.search(
            query="帮我分析一下库存数据，哪些商品库存不足？",
            knowledge_base_path="./knowledge",
            file_types=[FileType.EXCEL]
        )
        
        print(f"答案: {response.answer}")
        print(f"检索耗时: {response.search_time:.2f}秒")
        
        # 运行异步示例
        asyncio.run(example_usage())