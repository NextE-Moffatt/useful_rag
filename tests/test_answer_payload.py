"""结构化答案载荷解析的测试（不依赖网络与重依赖）。"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llm.answer_payload import extract_json_object, normalize_citations, parse_answer_payload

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


def test_falls_back_when_answer_missing():
    raw = '{"citations":[]}'
    answer, _, used_json = parse_answer_payload(raw, KNOWN)
    assert used_json is False
    assert answer == raw


def test_empty_response():
    answer, citations, used_json = parse_answer_payload("", KNOWN)
    assert (answer, citations, used_json) == ("", [], False)


def test_extract_json_object_returns_none_for_garbage():
    assert extract_json_object("没有大括号") is None


def test_normalize_citations_caps_length():
    raw = [{"file": "policy.md", "quote": f"片段{i}"} for i in range(30)]
    assert len(normalize_citations(raw, KNOWN)) == 12
