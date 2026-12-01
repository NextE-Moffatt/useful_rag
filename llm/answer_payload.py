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
from typing import Any, Iterable, Optional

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


def parse_answer_payload(
    raw_response: Optional[str], known_files: Iterable[str]
) -> tuple[str, list[dict[str, str]], bool]:
    """解析模型输出。

    Returns:
        (answer, citations, used_json)
        ``used_json`` 为 False 表示模型没有按约定格式返回，此时按纯文本处理，
        citations 为空——下游的引用校验会据此决定是否放行。
    """

    known = [str(item) for item in known_files]
    if not raw_response or not raw_response.strip():
        return "", [], False

    payload = extract_json_object(raw_response)
    if payload is None or "answer" not in payload:
        logger.warning("模型未返回约定 JSON，按纯文本处理")
        return strip_code_fence(raw_response), [], False

    answer = _clean_field(payload.get("answer"))
    citations = normalize_citations(payload.get("citations"), known)

    if not answer:
        logger.warning("模型返回的 answer 为空，回退为原始文本")
        return strip_code_fence(raw_response), citations, True

    return answer, citations, True
