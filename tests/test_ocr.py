"""OCR 模块测试：后端选择、缓存、扫描件回退。

不依赖真实模型：识别函数被替换成桩，重点验「调度与降级」是否正确。
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import ocr  # noqa: E402

@pytest.fixture
def cache_dir():
    directory = Path(tempfile.mkdtemp(prefix="ocr-cache-"))
    yield directory
    shutil.rmtree(directory, ignore_errors=True)


SCANNED_PDF = (
    REPO_ROOT
    / "knowledge"
    / "AI Knowledge"
    / "2025年度重庆市人工智能应用场景典型案例集（压缩版）.pdf"
)


def test_backend_none_returns_empty(monkeypatch):
    monkeypatch.setattr(ocr, "BACKEND", "none")
    assert ocr.backend_name() == "none"
    outcome = ocr.ocr_pdf(SCANNED_PDF)
    assert outcome.text == ""
    assert outcome.backend == "none"


def test_missing_file_returns_empty(monkeypatch):
    monkeypatch.setattr(ocr, "BACKEND", "paddle")
    outcome = ocr.ocr_pdf(REPO_ROOT / "不存在.pdf")
    assert outcome.text == ""


def test_cache_key_depends_on_page_limit(cache_dir, monkeypatch):
    monkeypatch.setattr(ocr, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(ocr, "BACKEND", "paddle")
    monkeypatch.setattr(ocr, "_paddle_available", lambda: True)
    if not SCANNED_PDF.exists():
        pytest.skip("样例扫描件缺失")

    key_a = ocr._cache_key(SCANNED_PDF)
    monkeypatch.setattr(ocr, "MAX_PAGES", 3)
    key_b = ocr._cache_key(SCANNED_PDF)
    assert key_a != key_b, "页数上限变化应产生不同的缓存键"


@pytest.mark.skipif(not SCANNED_PDF.exists(), reason="样例扫描件缺失")
def test_ocr_uses_cache_on_second_call(cache_dir, monkeypatch):
    monkeypatch.setattr(ocr, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(ocr, "BACKEND", "paddle")
    monkeypatch.setattr(ocr, "_paddle_available", lambda: True)
    monkeypatch.setattr(ocr, "_paddle_ocr_image", lambda png: "测试文本")

    first = ocr.ocr_pdf(SCANNED_PDF, max_pages=1)
    assert "测试文本" in first.text and not first.from_cache

    second = ocr.ocr_pdf(SCANNED_PDF, max_pages=1)
    assert second.from_cache is True
    assert second.text == first.text


@pytest.mark.skipif(not SCANNED_PDF.exists(), reason="样例扫描件缺失")
def test_vlm_failure_falls_back_to_paddle(cache_dir, monkeypatch):
    monkeypatch.setattr(ocr, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(ocr, "BACKEND", "vlm")
    monkeypatch.setattr(ocr, "_vlm_configured", lambda: True)
    monkeypatch.setattr(ocr, "_paddle_available", lambda: True)

    def broken_glm(_png):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(ocr, "_vlm_ocr_image", broken_glm)
    monkeypatch.setattr(ocr, "_paddle_ocr_image", lambda png: "paddle 结果")

    outcome = ocr.ocr_pdf(SCANNED_PDF, max_pages=1)
    assert "paddle 结果" in outcome.text
    assert outcome.backend == "paddle"


def test_extractors_skips_ocr_when_unavailable(monkeypatch):
    import extractors

    monkeypatch.setattr(ocr, "available", lambda: False)
    assert extractors._ocr_fallback(SCANNED_PDF) == ""
