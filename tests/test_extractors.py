"""文档抽取入口的测试：原生扩展与回退路径的行为一致性。"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import extractors

KB = REPO_ROOT / "knowledge"
SAMPLE_PDF = KB / "Financial Report Data" / "上汽集团 2025 Q3.pdf"
SAMPLE_XLSX = KB / "E-commerce Data" / "inventory.xlsx"
CJK = re.compile(r"[\u4e00-\u9fff]")


def test_missing_file_returns_empty():
    assert extractors.pdf_text(REPO_ROOT / "不存在.pdf") == ""
    assert extractors.excel_sheets(REPO_ROOT / "不存在.xlsx") is None


def test_backend_name_is_known_value():
    assert extractors.backend_name() in {"rust", "python"}


@pytest.mark.skipif(not SAMPLE_PDF.exists(), reason="示例知识库缺失")
def test_pdf_text_extracts_chinese():
    text = extractors.pdf_text(SAMPLE_PDF)
    assert len(text) > 1000
    assert len(CJK.findall(text)) > 500


@pytest.mark.skipif(not SAMPLE_PDF.exists(), reason="示例知识库缺失")
def test_pdf_fallback_matches_native_quality():
    """原生与回退路径抽到的汉字数应一致——证明加速没有牺牲解析质量。

    回退路径会额外插入 ``[第N页]`` 标记，比对前先去掉，否则会差出 2×页数 个汉字。
    """

    if not extractors.native_available():
        pytest.skip("未安装原生扩展")

    native_text = extractors.pdf_text(SAMPLE_PDF)
    python_text = extractors._pdf_text_python(SAMPLE_PDF)
    assert native_text, "原生路径无输出"
    assert python_text, "回退路径无输出"

    stripped = re.sub(r"\[第\d+页\]", "", python_text)
    assert len(CJK.findall(native_text)) == len(CJK.findall(stripped))


def test_pdf_text_falls_back_when_native_missing(monkeypatch):
    monkeypatch.setattr(extractors, "_ragnative", None)
    monkeypatch.setattr(extractors, "NATIVE_AVAILABLE", False)
    assert extractors.native_available() is False
    assert extractors.backend_name() == "python"


@pytest.mark.skipif(not SAMPLE_XLSX.exists(), reason="示例数据缺失")
def test_excel_sheets_structure():
    data = extractors.excel_sheets(SAMPLE_XLSX)
    assert data is not None and data, "未读到任何工作表"
    first = next(iter(data.values()))
    assert data.keys() is not None
    assert any("sku" in cell.lower() for cell in first[0]), first[0][:5]
    assert len(first) >= 10
