"""结构化答案载荷解析的测试（不依赖网络与重依赖）。"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llm.answer_payload import (
    extract_json_object,
    normalize_citations,
    parse_answer_payload,
    parse_answer_payload_checked,
)

KNOWN = ["/kb/Financial Report Data/三一重工 2025 Q3.pdf", "/kb/docs/policy.md"]


def test_parses_plain_json():
    raw = '{"answer":"营收 1238.5 亿元。","citations":[{"file":"/kb/docs/policy.md","quote":"密码长度至少 12 位"}]}'
    answer, citations, used_json = parse_answer_payload(raw, KNOWN)
    assert used_json is True
    assert answer == "营收 1238.5 亿元。"
    assert citations == [{"file": "/kb/docs/policy.md", "quote": "密码长度至少 12 位"}]


def test_parses_fenced_json():
    raw = '```json\n{"answer":"结论","citations":[]}\n```'
    answer, citations, used_json = parse_answer_payload(raw, KNOWN)
    assert (answer, citations, used_json) == ("结论", [], True)


def test_parses_json_with_surrounding_prose():
    raw = '好的，以下是答案：{"answer":"结论","citations":[]} 希望有帮助。'
    answer, _, used_json = parse_answer_payload(raw, KNOWN)
    assert used_json is True
    assert answer == "结论"


def test_resolves_basename_to_full_path():
    raw = '{"answer":"x","citations":[{"file":"三一重工 2025 Q3.pdf","quote":"营业收入"}]}'
    _, citations, _ = parse_answer_payload(raw, KNOWN)
    assert citations[0]["file"] == "/kb/Financial Report Data/三一重工 2025 Q3.pdf"


def test_drops_unknown_file():
    raw = '{"answer":"x","citations":[{"file":"不存在的.pdf","quote":"q"}]}'
    _, citations, _ = parse_answer_payload(raw, KNOWN)
    assert citations == []


def test_drops_empty_quote_and_duplicates():
    raw = (
        '{"answer":"x","citations":['
        '{"file":"/kb/docs/policy.md","quote":""},'
        '{"file":"/kb/docs/policy.md","quote":"同一句"},'
        '{"file":"docs/policy.md","quote":"同一句"}'
        "]}"
    )
    _, citations, _ = parse_answer_payload(raw, KNOWN)
    assert len(citations) == 1
    assert citations[0]["quote"] == "同一句"


def test_tolerates_citations_not_a_list():
    raw = '{"answer":"x","citations":"不应该长这样"}'
    _, citations, used_json = parse_answer_payload(raw, KNOWN)
    assert used_json is True
    assert citations == []


def test_tolerates_single_citation_object():
    raw = '{"answer":"x","citations":{"file":"policy.md","quote":"q"}}'
    _, citations, _ = parse_answer_payload(raw, KNOWN)
    assert len(citations) == 1


def test_strips_wrapping_quotes():
    raw = '{"answer":"「带引号的答案」","citations":[]}'
    answer, _, _ = parse_answer_payload(raw, KNOWN)
    assert answer == "带引号的答案"


def test_falls_back_to_text_when_not_json():
    raw = "这是一段普通回答，没有 JSON。"
    answer, citations, used_json = parse_answer_payload(raw, KNOWN)
    assert used_json is False
    assert citations == []
    assert answer == raw


def test_missing_answer_is_reported_not_passed_through():
    """缺 answer 时不能把原始 JSON 当答案返回给用户，必须标出问题。"""

    result = parse_answer_payload_checked('{"citations":[]}', KNOWN)
    assert result.ok is False
    assert result.answer == ""
    assert result.problem and "answer" in result.problem


def test_blank_content_is_a_problem():
    """端点在 JSON 模式失败时会把输出替换成空格，finish_reason 仍是 stop。"""

    result = parse_answer_payload_checked("   \n\t  ", KNOWN)
    assert result.ok is False
    assert result.problem and "空白" in result.problem


def test_citations_wrong_type_is_rejected_by_schema():
    result = parse_answer_payload_checked(
        '{"answer":"结论","citations":"应该是数组"}', KNOWN
    )
    assert result.ok is False
    assert result.answer == "结论"          # 能救的部分先保住
    assert "citations" in (result.problem or "")


def test_citation_quote_too_long_is_rejected():
    """摘录长度受 schema 约束，避免模型塞整段原文。"""

    long_quote = "x" * 300
    result = parse_answer_payload_checked(
        '{"answer":"结论","citations":[{"file":"policy.md","quote":"' + long_quote + '"}]}',
        KNOWN,
    )
    assert result.ok is False
    assert "quote" in (result.problem or "")


def test_valid_payload_passes_schema():
    result = parse_answer_payload_checked(
        '{"answer":"结论","citations":[{"file":"policy.md","quote":"密码长度至少 12 位"}]}',
        KNOWN,
    )
    assert result.ok is True
    assert result.citations[0]["file"] == "/kb/docs/policy.md"


def test_empty_response():
    answer, citations, used_json = parse_answer_payload("", KNOWN)
    assert (answer, citations, used_json) == ("", [], False)


def test_extract_json_object_returns_none_for_garbage():
    assert extract_json_object("没有大括号") is None


def test_normalize_citations_caps_length():
    raw = [{"file": "policy.md", "quote": f"片段{i}"} for i in range(30)]
    assert len(normalize_citations(raw, KNOWN)) == 12


class _StubCaller:
    """按顺序返回预设响应，记录调用次数，用于验证修复重试。"""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[str] = []

    def is_available(self) -> bool:
        return True

    def call_llm(self, prompt: str = "", **_kwargs):
        self.calls.append(prompt)
        return self._responses.pop(0) if self._responses else ""


def _bare_qa(responses):
    from knowledge_qa import KnowledgeBaseQA

    qa = KnowledgeBaseQA.__new__(KnowledgeBaseQA)  # 跳过 __init__，避免依赖真实 key
    qa.llm_caller = _StubCaller(responses)
    return qa


def test_repair_retry_recovers_from_bad_schema():
    qa = _bare_qa(['{"citations":[]}', '{"answer":"修好了","citations":[]}'])
    answer, _citations, fmt, issue = qa._generate_answer("prompt", KNOWN)
    assert (answer, fmt, issue) == ("修好了", "json", None)
    assert len(qa.llm_caller.calls) == 2
    assert "不合格" in qa.llm_caller.calls[1], "第二次调用应带上错误反馈"


def test_repair_not_attempted_on_blank_output():
    """空白输出说明 JSON 模式被服务端吞掉了，直接重试没有意义。"""

    qa = _bare_qa(["   "])
    answer, _citations, _fmt, issue = qa._generate_answer("prompt", KNOWN)
    assert answer == ""
    assert issue and "空白" in issue
    assert len(qa.llm_caller.calls) == 1


def test_missing_citations_is_schema_valid():
    """citations 有默认值；要不要引用由下游 grounding 判定，不在 schema 层拒绝。"""

    result = parse_answer_payload_checked('{"answer":"第一版"}', KNOWN)
    assert result.ok is True
    assert result.citations == []


def test_gives_up_after_one_repair_and_reports_issue():
    bad = '{"answer":"第一版","citations":"类型不对"}'
    qa = _bare_qa([bad, bad])
    answer, _citations, fmt, issue = qa._generate_answer("prompt", KNOWN)
    assert answer == "第一版"
    assert fmt == "json"
    assert issue and "citations" in issue, "两次都不合格时必须留下问题记录"
    assert len(qa.llm_caller.calls) == 2
