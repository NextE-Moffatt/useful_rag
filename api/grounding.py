"""引用硬校验：不允许返回无法落地的引用。

设计原则：把"悄悄答错"变成"明确失败"。RAG 系统里最危险的失败模式不是
报错，而是给出带引用、看起来可信、实际是编造的答案。因此在出参之前，
每条引用都要能反查到真实文件；如果提供了原文摘录，摘录必须逐字存在。
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)


class GroundingError(RuntimeError):
    """引用无法落地时抛出。"""


_TEXT_SUFFIXES = {".md", ".txt", ".log", ".csv", ".json", ".yaml", ".yml"}
_PDF_SUFFIXES = {".pdf"}

# 进程内文本缓存：同一请求内多次校验同一文件时避免重复抽取。
_TEXT_CACHE: dict[tuple[str, int, int], tuple[str, bool]] = {}


def _cache_key(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return (str(path.resolve()), stat.st_size, int(stat.st_mtime))


def _read_text_file(path: Path, limit: int) -> tuple[str, bool]:
    for encoding in ("utf-8", "gbk"):
        try:
            with path.open("r", encoding=encoding, errors="ignore") as handle:
                return handle.read(limit), True
        except (UnicodeDecodeError, OSError):
            continue
    return "", False


def _read_pdf_text(path: Path, limit: int) -> tuple[str, bool]:
    """优先用 pdftotext（快），不可用时退回 pdfplumber（慢但纯 Python）。"""

    try:
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=True) as tmp:
            result = subprocess.run(
                ["pdftotext", "-layout", str(path), tmp.name],
                capture_output=True,
                timeout=30,
            )
            if result.returncode == 0:
                with open(tmp.name, "r", encoding="utf-8", errors="ignore") as handle:
                    return handle.read(limit), True
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass

    try:
        import pdfplumber

        chunks: list[str] = []
        total = 0
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                chunks.append(text)
                total += len(text)
                if total >= limit:
                    break
        return "\n".join(chunks)[:limit], True
    except Exception as exc:  # pragma: no cover - 依赖外部解析器
        logger.debug("PDF 文本读取失败 %s: %s", path, exc)
        return "", False


def read_document_text(path: Path, limit: int = 200_000) -> tuple[str, bool]:
    """返回 (文本, 是否可校验)。可校验为 False 表示无法读取该格式，跳过摘录比对。"""

    key = _cache_key(path)
    cached = _TEXT_CACHE.get(key)
    if cached is not None:
        return cached

    suffix = path.suffix.lower()
    if suffix in _TEXT_SUFFIXES:
        value = _read_text_file(path, limit)
    elif suffix in _PDF_SUFFIXES:
        value = _read_pdf_text(path, limit)
    else:
        value = ("", False)

    _TEXT_CACHE[key] = value
    return value


# 比对摘录时忽略的字符：空白、中文标点与包裹用的引号括号。
# 故意不剔除 ASCII 的 . , - 等符号——它们在数字里有意义（12.34 与 1234 不能视为相同）。
_IGNORED_CHARS = set(
    " \t\r\n\u3000"
    "，。、；：！？…·（）【】《》「」『』“”‘’"
)


def _normalize_for_match(text: str) -> str:
    return "".join(char for char in text if char not in _IGNORED_CHARS)


def verify_citations(
    *,
    answer: str,
    files: Iterable[str],
    root: Path,
    quotes: Optional[Iterable[dict]] = None,
) -> list[str]:
    """校验引用，返回问题列表（空列表表示通过）。

    - 文件必须真实存在于知识库内；
    - 若提供了 ``{"file": ..., "quote": ...}``，摘录必须逐字出现在原文中。
    """

    problems: list[str] = []
    root_resolved = root.resolve()
    file_list = [str(item) for item in files if item]

    if not answer or not answer.strip():
        problems.append("答案为空")

    if not file_list:
        # 允许"明确拒答"的场景没有引用，但必须有拒答表述，否则视为无依据作答。
        refusal_markers = ("无法", "未能", "没有找到", "未找到", "不足以")
        if not any(marker in answer for marker in refusal_markers):
            problems.append("答案缺少引用，且未明确声明信息不足")
        return problems

    for raw in file_list:
        candidate = Path(raw)
        target = candidate if candidate.is_absolute() else root_resolved / candidate
        try:
            resolved = target.resolve()
        except OSError:
            problems.append(f"引用路径无法解析: {raw}")
            continue
        if not resolved.exists():
            problems.append(f"引用文件不存在: {raw}")
            continue
        if not resolved.is_relative_to(root_resolved):
            problems.append(f"引用文件越出知识库范围: {raw}")

    for quote in quotes or []:
        file_ref = str(quote.get("file") or "")
        text_ref = str(quote.get("quote") or "").strip()
        if not file_ref or not text_ref:
            continue
        candidate = Path(file_ref)
        target = candidate if candidate.is_absolute() else root_resolved / candidate
        if not target.exists():
            problems.append(f"引用文件不存在: {file_ref}")
            continue
        content, verifiable = read_document_text(target)
        if not verifiable:
            continue
        normalized_content = _normalize_for_match(content)
        normalized_quote = _normalize_for_match(text_ref)
        if normalized_quote and normalized_quote not in normalized_content:
            problems.append(f"引用摘录无法在原文中定位: {file_ref}")

    return problems


def assert_citations_grounded(
    *,
    answer: str,
    files: Iterable[str],
    root: Path,
    quotes: Optional[Iterable[dict]] = None,
) -> None:
    """校验不通过时抛 ``GroundingError``，由调用方决定如何对外表达。"""

    problems = verify_citations(answer=answer, files=files, root=root, quotes=quotes)
    if problems:
        raise GroundingError("；".join(problems))
