"""Content preview extraction and LLM-based description generation for knowledge files."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llm.llm_client import LLMCaller

# Supported file types grouped by preview reader
_TEXT_SUFFIXES = {".md", ".txt", ".log", ".csv", ".json"}
_EXCEL_SUFFIXES = {".xlsx", ".xls"}
_PDF_SUFFIXES = {".pdf"}

# System prompt for LLM description generation
_SYSTEM_PROMPT = (
    "你是一个文档内容分析助手。请根据提供的文件内容片段，"
    "用一句话（不超过60字）描述该文件的主要内容和用途。"
    "直接输出描述文本，不要加引号、不要编号、不要多余解释。"
    "如果内容无法判断或为空，请回复'未知内容'。"
)


def _read_text_preview(path: Path, max_lines: int = 10, max_chars: int = 1500) -> str:
    """Read first non-blank lines from a text file with encoding fallback."""
    for encoding in ("utf-8", "gbk"):
        try:
            with path.open("r", encoding=encoding, errors="ignore") as f:
                lines: list[str] = []
                total = 0
                for line in f:
                    if len(lines) >= max_lines:
                        break
                    stripped = line.strip()
                    if not stripped:
                        continue
                    lines.append(stripped)
                    total += len(stripped)
                    if total >= max_chars:
                        break
                return "\n".join(lines)
        except (UnicodeDecodeError, OSError):
            continue
    return ""


def _read_excel_preview(path: Path, max_rows: int = 10) -> str:
    """Extract first sheet name + column headers + first N rows.

    优先走 Rust（calamine），单表读取在毫秒级；失败时由 extractors 回退 pandas。
    这里不直接读全表，只取首个工作表的表头与少量数据行。
    """

    try:
        from extractors import excel_sheets

        data = excel_sheets(path)
        if not data:
            return ""
        sheet = next(iter(data))
        rows = data[sheet]
        if not rows:
            return ""
        header = rows[0]
        body = rows[1 : max_rows + 1]
        parts: list[str] = [f"[Sheet: {sheet}]"]
        parts.append("Columns: " + ", ".join(str(cell) for cell in header[:8]))
        for row in body:
            parts.append(" | ".join(str(cell) for cell in row[:8]))
        return "\n".join(parts)[:2000]
    except Exception:
        return ""


def _read_pdf_preview(path: Path, max_chars: int = 1000) -> str:
    """Extract text from the first page of a PDF."""
    import pdfplumber

    try:
        with pdfplumber.open(path) as pdf:
            if not pdf.pages:
                return ""
            text = pdf.pages[0].extract_text() or ""
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            preview = "\n".join(lines[:15])
            return preview[:max_chars]
    except Exception:
        return ""


def _get_preview(path: Path) -> str:
    """Dispatch to the appropriate preview reader based on file extension."""
    suffix = path.suffix.lower()
    if suffix in _TEXT_SUFFIXES:
        return _read_text_preview(path, max_lines=20 if suffix == ".json" else 10)
    if suffix in _EXCEL_SUFFIXES:
        return _read_excel_preview(path)
    if suffix in _PDF_SUFFIXES:
        return _read_pdf_preview(path)
    return ""


def _llm_describe(path: Path, preview: str, llm_caller: LLMCaller) -> str:
    """Call LLM to generate a concise description for the file."""
    if not preview or not preview.strip():
        return ""

    prompt = (
        f"文件名：{path.name}\n"
        f"内容片段：\n{preview[:1200]}\n\n"
        "请描述该文件的主要内容和用途："
    )

    try:
        response = llm_caller.call_llm(prompt=prompt, system_prompt=_SYSTEM_PROMPT)
        if not response or not response.strip():
            return ""
        cleaned = response.strip().strip("`").strip()
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()
        cleaned = cleaned.strip('"').strip("'").strip()
        if not cleaned or cleaned == "未知内容":
            return ""
        return cleaned
    except Exception:
        return ""


def _simple_description(path: Path) -> str:
    """Fallback simple description (mirrors the original _describe_path logic)."""
    if path.is_dir():
        return f"Contains knowledge files under {path.name}."
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return f"Excel data file named {path.name}."
    if suffix == ".pdf":
        return f"PDF document named {path.name}."
    if suffix in {".md", ".txt"}:
        return f"Text knowledge document named {path.name}."
    return f"Knowledge file named {path.name}."


def describe_path_with_llm(path: Path, llm_caller: LLMCaller | None) -> str:
    """Generate a description for a file or directory.

    For directories, returns a simple inherited description (no LLM needed).
    For files, reads a content preview, calls LLM, falls back to simple
    description on any failure.
    """
    if path.is_dir():
        return _simple_description(path)

    if llm_caller:
        preview = _get_preview(path)
        if preview:
            llm_desc = _llm_describe(path, preview, llm_caller)
            if llm_desc:
                return llm_desc

    return _simple_description(path)
