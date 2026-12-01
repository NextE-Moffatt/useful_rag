"""P0 加固项的回归测试：鉴权、路径边界、索引落盘位置、引用校验、启动校验。

这些用例的价值在于：任何一项被改坏，都会立刻失败，而不是悄悄退化成
"看起来能跑、实际越权或答错"。
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# 环境必须在导入 api.main 之前就位（模块级会读取配置并创建 storage）。
_WORK = Path(tempfile.mkdtemp(prefix="rag-test-"))
_KB = _WORK / "knowledge"
(_KB / "docs").mkdir(parents=True)
(_KB / "docs" / "policy.md").write_text("# 安全策略\n\n密码长度至少 12 位。\n", encoding="utf-8")
(_KB / "readme.txt").write_text("库存低于安全库存时需要补货。\n", encoding="utf-8")

os.environ.update(
    API_DATA_DIR=str(_WORK / "data"),
    API_INDEX_DIR=str(_WORK / "data" / "index"),
    API_DEFAULT_KNOWLEDGE_PATH=str(_KB),
    API_KEY="test-key",
    API_REQUIRE_AUTH="true",
    API_ALLOW_NO_LLM="true",
    LLM_API_KEY="",
    LLM_TEST_ON_INIT="false",
)

from fastapi.testclient import TestClient  # noqa: E402

from api.config import get_settings, validate_runtime  # noqa: E402
from api.grounding import verify_citations  # noqa: E402
from api.main import app  # noqa: E402

HEADERS = {"X-API-Key": "test-key"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_is_open(client):
    assert client.get("/health").status_code == 200


def test_missing_api_key_is_rejected(client):
    assert client.get("/api/v1/knowledge/files").status_code == 401


def test_wrong_api_key_is_rejected(client):
    response = client.get("/api/v1/knowledge/files", headers={"X-API-Key": "nope"})
    assert response.status_code == 401


def test_list_files_with_key(client):
    response = client.get("/api/v1/knowledge/files", headers=HEADERS)
    assert response.status_code == 200
    assert any(item["name"] == "docs" for item in response.json()["items"])


@pytest.mark.parametrize("bad_path", ["../../etc", "..", "/etc", "docs/../../.."])
def test_directory_traversal_on_list_is_rejected(client, bad_path):
    response = client.get(
        "/api/v1/knowledge/files", headers=HEADERS, params={"path": bad_path}
    )
    assert response.status_code == 400


def test_directory_traversal_on_create_is_rejected(client):
    response = client.post(
        "/api/v1/knowledge/folders", headers=HEADERS, json={"path": "../escaped"}
    )
    assert response.status_code == 400
    assert not (_WORK / "escaped").exists()
    assert not (_KB.parent / "escaped").exists()


def test_create_folder_inside_root(client):
    response = client.post(
        "/api/v1/knowledge/folders", headers=HEADERS, json={"path": "ok/sub"}
    )
    assert response.status_code == 201
    assert (_KB / "ok" / "sub").is_dir()


def test_download_rejects_absolute_path(client):
    response = client.get(
        "/api/v1/knowledge/files/download",
        headers=HEADERS,
        params={"path": "/etc/passwd"},
    )
    assert response.status_code == 400


def test_download_existing_file(client):
    response = client.get(
        "/api/v1/knowledge/files/download",
        headers=HEADERS,
        params={"path": "docs/policy.md"},
    )
    assert response.status_code == 200
    assert "安全策略" in response.text


def test_delete_root_is_refused(client):
    response = client.delete(
        "/api/v1/knowledge/files", headers=HEADERS, params={"path": "."}
    )
    assert response.status_code in (400, 404)
    assert _KB.exists()


def test_rebuild_index_writes_to_overlay_not_knowledge(client):
    before = sorted(p.name for p in _KB.rglob("data_structure.md"))
    response = client.post("/api/v1/knowledge/rebuild-index", headers=HEADERS)
    after = sorted(p.name for p in _KB.rglob("data_structure.md"))
    index_files = list(Path(os.environ["API_INDEX_DIR"]).rglob("data_structure.md"))

    assert response.status_code == 200, response.text
    assert before == after, "索引不应写回知识库目录"
    assert index_files, "索引应写入叠加目录"


def test_data_structure_reads_from_overlay(client):
    client.post("/api/v1/knowledge/rebuild-index", headers=HEADERS)
    response = client.get(
        "/api/v1/knowledge/data-structure", headers=HEADERS, params={"path": "docs"}
    )
    assert response.status_code == 200
    assert "policy.md" in response.json()["content"]


def test_grounding_accepts_real_quote():
    problems = verify_citations(
        answer="密码至少 12 位。",
        files=["docs/policy.md"],
        root=_KB,
        quotes=[{"file": "docs/policy.md", "quote": "密码长度至少 12 位"}],
    )
    assert problems == []


def test_grounding_rejects_fabricated_quote():
    problems = verify_citations(
        answer="密码至少 8 位。",
        files=["docs/policy.md"],
        root=_KB,
        quotes=[{"file": "docs/policy.md", "quote": "密码至少 8 位"}],
    )
    assert any("无法在原文中定位" in item for item in problems)


def test_grounding_tolerates_punctuation_and_space_differences():
    """模型抄摘录时常改标点或断行，这类差异不应判为编造。"""

    problems = verify_citations(
        answer="密码长度至少 12 位。",
        files=["docs/policy.md"],
        root=_KB,
        quotes=[{"file": "docs/policy.md", "quote": "密码长度至少\n12 位"}],
    )
    assert problems == []


def test_grounding_still_rejects_different_number():
    """标点容错不能把数字差异也一起放过。"""

    problems = verify_citations(
        answer="密码长度至少 12 位。",
        files=["docs/policy.md"],
        root=_KB,
        quotes=[{"file": "docs/policy.md", "quote": "密码长度至少 8 位"}],
    )
    assert any("无法在原文中定位" in item for item in problems)


def test_grounding_rejects_missing_file():
    problems = verify_citations(answer="答案", files=["docs/ghost.md"], root=_KB)
    assert any("不存在" in item for item in problems)


def test_grounding_rejects_answer_without_citations():
    problems = verify_citations(answer="这是一个确定的结论。", files=[], root=_KB)
    assert any("缺少引用" in item for item in problems)


def test_grounding_allows_explicit_refusal():
    problems = verify_citations(
        answer="知识库中没有找到相关信息，无法回答该问题。", files=[], root=_KB
    )
    assert problems == []


def test_grounding_rejects_path_escape():
    problems = verify_citations(answer="x", files=["../../../etc/passwd"], root=_KB)
    assert problems != []


def test_runtime_validation_fails_without_llm_key(monkeypatch):
    monkeypatch.setenv("API_ALLOW_NO_LLM", "false")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(RuntimeError) as excinfo:
        validate_runtime(get_settings())
    assert "LLM_API_KEY" in str(excinfo.value)


def test_runtime_validation_fails_when_auth_required_without_key(monkeypatch):
    monkeypatch.setenv("API_ALLOW_NO_LLM", "true")
    monkeypatch.setenv("API_REQUIRE_AUTH", "true")
    monkeypatch.delenv("API_KEY", raising=False)
    with pytest.raises(RuntimeError) as excinfo:
        validate_runtime(get_settings())
    assert "API_KEY" in str(excinfo.value)
