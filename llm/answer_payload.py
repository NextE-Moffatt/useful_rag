"""解析大模型返回的结构化答案载荷。

约定格式：

    {"answer": "...", "citations": [{"file": "...", "quote": "..."}]}

模型不一定老实：可能包代码块、可能前后带说明文字、可能把 citations 写成
字符串或缺失。这里的职责是把这些情况收敛成「一个答案 + 一组可校验引用」，
无法解析时退回纯文本，绝不因为格式问题把整次问答判死。
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

logger = logging.getLogger(__name__)

MAX_CITATIONS = 12
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*|\s*```\s*$")
_WRAPPER_CHARS = " \t\r\n\"'「」『』“”‘’"


def strip_code_fence(text: str) -> str:
    """去掉可能包裹 JSON 的 ```json ... ``` 标记。"""

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_RE.sub("", cleaned)
    return cleaned.strip()


def extract_json_object(text: str) -> Optional[dict[str, Any]]:
    """尽力从文本中抽出一个 JSON 对象。"""

    cleaned = strip_code_fence(text)
    if not cleaned:
        return None

    for candidate in (cleaned, _slice_outer_braces(cleaned)):
        if not candidate:
            continue
        try:
            payload = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(payload, dict):
            return payload

    return None


def _slice_outer_braces(text: str) -> Optional[str]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    return text[start : end + 1]


def _clean_field(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().strip(_WRAPPER_CHARS).strip()


def _resolve_file(raw_name: str, known_files: Iterable[str]) -> Optional[str]:
    """把模型给的文件名对齐到真实检索到的文件路径。

    模型常把全路径写成文件名，也可能写出不存在的文件。这里只接受能对上
    候选文件的引用，对不上的直接丢弃——比带进下游校验再失败更合理。
    """

    if not raw_name:
        return None

    known = [str(item) for item in known_files]
    normalized = raw_name.replace("\\", "/").strip()

    for path in known:
        if path.replace("\\", "/") == normalized:
            return path

    for path in known:
        posix = path.replace("\\", "/")
        if posix.endswith("/" + normalized):
            return path

    tail = normalized.rsplit("/", 1)[-1]
    matches = [path for path in known if path.replace("\\", "/").rsplit("/", 1)[-1] == tail]
    if len(matches) == 1:
        return matches[0]

    return None


def normalize_citations(
    raw_citations: Any, known_files: Iterable[str]
) -> list[dict[str, str]]:
    """把模型的 citations 字段规整成 [{file, quote}]，丢弃无法落地的项。"""

    if isinstance(raw_citations, dict):
        raw_citations = [raw_citations]
    if not isinstance(raw_citations, list):
        return []

    known = [str(item) for item in known_files]
    results: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for item in raw_citations:
        if not isinstance(item, dict):
            continue

        file_ref = _resolve_file(_clean_field(item.get("file")), known)
        quote = _clean_field(item.get("quote"))

        if not file_ref or not quote:
            logger.debug("丢弃无法落地的引用: file=%r quote=%r", item.get("file"), quote)
            continue

        key = (file_ref, quote)
        if key in seen:
            continue
        seen.add(key)
        results.append({"file": file_ref, "quote": quote})

        if len(results) >= MAX_CITATIONS:
            break

    return results


@dataclass
class ParseResult:
    """一次解析的完整结果，含失败原因——降级必须是可观测的。"""

    answer: str = ""
    citations: list[dict[str, str]] = field(default_factory=list)
    used_json: bool = False
    problem: Optional[str] = None

    @property
    def ok(self) -> bool:
        return bool(self.answer) and self.problem is None


class CitationPayload(BaseModel):
    """单条引用。限制类型与长度，防止模型塞进整段原文或嵌套对象。"""

    file: str = Field(min_length=1)
    quote: str = Field(min_length=1, max_length=200)

    @field_validator("file", "quote")
    @classmethod
    def _strip(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("字段为空")
        return cleaned


class AnswerPayload(BaseModel):
    """模型应当返回的结构。端点不支持 json_schema，因此只能在这里校验。"""

    answer: str = Field(min_length=1)
    citations: list[CitationPayload] = Field(default_factory=list)

    @field_validator("answer")
    @classmethod
    def _strip_answer(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("answer 为空")
        return cleaned


def parse_answer_payload(
    raw_response: Optional[str], known_files: Iterable[str]
) -> tuple[str, list[dict[str, str]], bool]:
    """解析模型输出（兼容旧调用方式）。

    Returns:
        (answer, citations, used_json)
    """

    result = parse_answer_payload_checked(raw_response, known_files)
    return result.answer, result.citations, result.used_json


def parse_answer_payload_checked(
    raw_response: Optional[str], known_files: Iterable[str]
) -> ParseResult:
    """按 Pydantic 模型校验模型输出，失败时给出可读原因。

    端点的 response_format 只支持 ``json_object``：它保证语法合法，但不保证
    字段齐全、类型正确。更糟的是，输出无法识别为 JSON 时 API 会把内容替换成
    空格（U+0020）并仍然返回 finish_reason=stop——所以「空白内容」必须当成
    一种明确的失败，而不是空答案。
    """

    known = [str(item) for item in known_files]

    if raw_response is None:
        return ParseResult(problem="模型未返回内容")

    if not raw_response.strip():
        return ParseResult(
            problem="模型返回空白内容（JSON 模式下非 JSON 输出会被替换为空格）"
        )

    payload = extract_json_object(raw_response)
    if payload is None:
        logger.warning("模型未返回可解析的 JSON，按纯文本处理")
        return ParseResult(
            answer=strip_code_fence(raw_response),
            used_json=False,
            problem="输出不是合法 JSON",
        )

    try:
        validated = AnswerPayload.model_validate(payload)
    except ValidationError as exc:
        detail = _summarize_validation_error(exc)
        logger.warning("模型输出不符合约定结构: %s", detail)
        return ParseResult(
            answer=_clean_field(payload.get("answer")),
            citations=normalize_citations(payload.get("citations"), known),
            used_json=True,
            problem=f"输出结构不符合约定：{detail}",
        )

    citations = normalize_citations(
        [item.model_dump() for item in validated.citations], known
    )
    return ParseResult(
        answer=_clean_field(validated.answer), citations=citations, used_json=True
    )


def _summarize_validation_error(exc: ValidationError) -> str:
    """把 Pydantic 的错误压成一句话，便于回喂给模型和自我诊断。"""

    parts: list[str] = []
    for error in exc.errors()[:3]:
        location = ".".join(str(item) for item in error.get("loc", ()))
        message = error.get("msg", "未知错误")
        parts.append(f"{location or '<root>'} {message}")
    return "；".join(parts)
