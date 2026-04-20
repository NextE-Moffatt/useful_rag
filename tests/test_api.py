import pytest
import asyncio
from httpx import AsyncClient
from fastapi import FastAPI

from ..app import app
from ..models.request_models import SearchRequest, SearchMode


@pytest.fixture
async def client():
    """测试客户端"""
    async with AsyncClient(app=app, base_url="http://test") as client:
        yield client


@pytest.mark.asyncio
async def test_health_check(client):
    """测试健康检查接口"""
    response = await client.get("/health")
    assert response.status_code == 200
    
    data = response.json()
    assert "status" in data
    assert "version" in data
    assert data["status"] == "healthy"


@pytest.mark.asyncio
async def test_search_endpoint(client):
    """测试搜索接口"""
    search_request = SearchRequest(
        query="测试查询",
        knowledge_base_path="./knowledge",
        max_iterations=3,
        search_mode=SearchMode.AUTO
    )
    
    response = await client.post("/search", json=search_request.dict())
    assert response.status_code == 200
    
    data = response.json()
    assert "answer" in data
    assert "sources" in data
    assert "confidence" in data
    assert "search_time" in data


@pytest.mark.asyncio
async def test_knowledge_structure(client):
    """测试知识库结构接口"""
    request_data = {
        "knowledge_base_path": "./knowledge",
        "max_depth": 2
    }
    
    response = await client.post("/knowledge/structure", json=request_data)
    
    # 如果知识库不存在，应该返回404
    if response.status_code == 404:
        assert "未找到知识库" in response.json()["detail"]
    else:
        assert response.status_code == 200
        data = response.json()
        assert "knowledge_base_path" in data
        assert "total_directories" in data
        assert "total_files" in data


@pytest.mark.asyncio
async def test_invalid_search_request(client):
    """测试无效的搜索请求"""
    # 空查询
    invalid_request = {
        "query": "",
        "knowledge_base_path": "./knowledge"
    }
    
    response = await client.post("/search", json=invalid_request)
    assert response.status_code == 422  # 验证错误


@pytest.mark.asyncio
async def test_file_content_endpoint(client):
    """测试文件内容接口"""
    # 测试读取 README.md 文件
    response = await client.get("/files/README.md/content", params={"offset": 0, "limit": 10})
    
    # 如果文件不存在，应该返回404
    if response.status_code == 404:
        assert "文件不存在" in response.json()["detail"]
    else:
        assert response.status_code == 200
        data = response.json()
        assert "file_path" in data
        assert "content" in data
        assert "offset" in data
        assert "limit" in data


@pytest.mark.asyncio
async def test_async_search_workflow(client):
    """测试异步搜索工作流"""
    # 创建异步任务
    search_request = {
        "query": "异步测试查询",
        "knowledge_base_path": "./knowledge",
        "max_iterations": 2
    }
    
    response = await client.post("/search/async", json=search_request)
    assert response.status_code == 200
    
    task_data = response.json()
    assert "task_id" in task_data
    assert "status" in task_data
    assert task_data["status"] == "pending"
    
    task_id = task_data["task_id"]
    
    # 检查任务状态
    response = await client.get(f"/search/async/{task_id}")
    assert response.status_code == 200
    
    status_data = response.json()
    assert status_data["task_id"] == task_id
    assert "status" in status_data


class TestErrorHandling:
    """错误处理测试"""
    
    @pytest.mark.asyncio
    async def test_invalid_knowledge_path(self, client):
        """测试无效的知识库路径"""
        search_request = {
            "query": "测试查询",
            "knowledge_base_path": "/invalid/path"
        }
        
        response = await client.post("/search", json=search_request)
        
        # 应该返回错误，但具体状态码取决于实现
        assert response.status_code in [400, 404, 500]
    
    @pytest.mark.asyncio
    async def test_nonexistent_task(self, client):
        """测试不存在的任务"""
        response = await client.get("/search/async/nonexistent-task")
        assert response.status_code == 404
        
        data = response.json()
        assert "任务不存在" in data["detail"]
    
    @pytest.mark.asyncio
    async def test_invalid_file_path(self, client):
        """测试无效的文件路径"""
        # 路径遍历攻击测试
        response = await client.get("/files/../../../etc/passwd/content")
        assert response.status_code == 400
        
        data = response.json()
        assert "无效的文件路径" in data["detail"]


if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v"])