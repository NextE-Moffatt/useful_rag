"""文档文本抽取的统一入口。

优先走 Rust 扩展（``_ragnative``），不可用或结果异常时回退到纯 Python 实现。
回退不是保险丝，而是常态路径的一部分：扩展没装、编译失败、遇到扫描件，
都应该能继续工作，只是慢一点。
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

try:  # pragma: no cover - 取决于部署环境是否编译了扩展
    import _ragnative  # type: ignore
except ImportError:  # pragma: no cover
    _ragnative = None
    NATIVE_AVAILABLE = False
else:
    NATIVE_AVAILABLE = True


# 少于这个字符数就认为抽取失败（多为扫描件或加密 PDF），转交回退实现。
_MIN_USEFUL_CHARS = 20

# auto: 有扩展就用，没有就回退；python: 强制回退（便于对比与排障）
_BACKEND = os.getenv("DOC_EXTRACTOR", "auto").strip().lower()


def native_available() -> bool:
    return NATIVE_AVAILABLE and _BACKEND != "python"


def _call_native(func, *args):
    """调用原生函数，任何失败都转成 None。

    注意这里必须捕获 ``BaseException``：PyO3 在 Rust panic 时抛的是
    ``PanicException``，它不是 ``Exception`` 的子类，``except Exception`` 拦不住，
    会直接把整次请求打挂。
    """

    try:
        return func(*args)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:  # noqa: BLE001 - 见上
        logger.warning("原生扩展调用失败(%s): %s", type(exc).__name__, exc)
        return None


def backend_name() -> str:
    return "rust" if native_available() else "python"


def _read_text_file(path: Path, limit: Optional[int] = None) -> str:
    for encoding in ("utf-8", "gbk"):
        try:
            with path.open("r", encoding=encoding, errors="ignore") as handle:
                return handle.read() if limit is None else handle.read(limit)
        except (UnicodeDecodeError, OSError):
            continue
    return ""


def _pdf_text_python(path: Path) -> str:
    """纯 Python 回退：pdfplumber，逐页提取并保留页码标记。"""

    try:
        import pdfplumber
    except ImportError:  # pragma: no cover
        return ""

    parts: list[str] = []
    try:
        with pdfplumber.open(str(path)) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                text = page.extract_text() or ""
                if text:
                    parts.append(f"\n[第{page_num}页]\n{text}\n")
    except Exception as exc:
        logger.warning("pdfplumber 抽取失败 %s: %s", path, exc)
        return ""

    return "".join(parts)


def pdf_text(path: str | Path) -> str:
    """抽取 PDF 全文。

    顺序：Rust 扩展 → pdfplumber → OCR（仅当两者都拿不到文本时）。

    Rust / pdfplumber 返回的文本不带页码标记（pdfplumber 回退会插入 ``[第N页]``）；
    OCR 路径一定带页码标记。引用粒度因此取决于实际命中的后端。
    """

    file_path = Path(path)
    if not file_path.exists():
        return ""

    text = ""
    if native_available():
        text = _call_native(_ragnative.pdf_text, str(file_path)) or ""
        if text and len(text.strip()) >= _MIN_USEFUL_CHARS:
            return text
        if text is not None and text.strip():
            logger.info("Rust 抽取内容过少，回退 Python: %s", file_path.name)

    text = _pdf_text_python(file_path)
    if len(text.strip()) >= _MIN_USEFUL_CHARS:
        return text

    # 到这里说明是扫描件（整页图片、无文字层），交给 OCR。
    ocr_text = _ocr_fallback(file_path)
    return ocr_text or text


def _ocr_fallback(file_path: Path) -> str:
    """扫描件兜底。OCR 很慢，所以只依赖缓存 + 页数上限，异常一律吞掉。"""

    try:
        import ocr
    except ImportError:
        return ""

    if not ocr.available():
        logger.info("未配置 OCR 后端，跳过扫描件: %s", file_path.name)
        return ""

    try:
        outcome = ocr.ocr_pdf(file_path)
    except Exception as exc:  # OCR 失败不能让整次检索崩掉
        logger.warning("OCR 失败 %s: %s", file_path.name, exc)
        return ""

    if outcome.text.strip():
        logger.info(
            "OCR 命中: %s (%s, %d 页%s)",
            file_path.name,
            outcome.backend,
            outcome.pages,
            ", 缓存" if outcome.from_cache else "",
        )
    return outcome.text


def excel_sheets(path: str | Path) -> Optional[dict[str, list[list[str]]]]:
    """读取 Excel，返回 工作表 -> 二维单元格文本；无法读取时返回 None。

    Rust 路径（calamine）比 pandas 快一个数量级；回退路径用 pandas 无表头读取，
    保证两种后端的返回结构一致。
    """

    file_path = Path(path)
    if not file_path.exists():
        return None

    if native_available():
        data = _call_native(_ragnative.excel_sheets, str(file_path))
        if data:
            return {name: [list(row) for row in rows] for name, rows in data.items()}

    try:
        import pandas as pd
    except ImportError:  # pragma: no cover
        return None

    try:
        sheets = pd.read_excel(file_path, sheet_name=None, header=None, dtype=str)
    except Exception as exc:
        logger.warning("pandas 读取 Excel 失败 %s: %s", file_path, exc)
        return None

    result: dict[str, list[list[str]]] = {}
    for name, frame in sheets.items():
        frame = frame.fillna("")
        result[str(name)] = [[str(cell) for cell in row] for row in frame.values.tolist()]
    return result


__all__ = [
    "NATIVE_AVAILABLE",
    "backend_name",
    "excel_sheets",
    "native_available",
    "pdf_text",
]
