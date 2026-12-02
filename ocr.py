"""扫描件 OCR：把「整页是图片」的 PDF 变成可检索文本。

两个后端，二选一或自动降级：

- ``vlm``：调用本地部署的 OCR 视觉语言模型（GLM-OCR、百度 Unlimited-OCR、
  PaddleOCR-VL 等）。走 OpenAI 兼容的 /chat/completions 视觉接口，
  因此 Ollama、vLLM、SGLang、MLX 等部署方式共用同一份客户端代码。
  旧配置里的 ``glm`` 视为 ``vlm`` 的别名，保持向后兼容。
- ``paddle``：本地 PaddleOCR（PP-OCR），纯 CPU 即可，无需模型服务。

选择逻辑：``OCR_BACKEND=auto`` 时先用 vlm（若配置了地址），不可用再退 paddle，
都不可用就返回空——由上游如实拒答，而不是编造内容。
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# --- 配置 ---

BACKEND = os.getenv("OCR_BACKEND", "auto").strip().lower()
VLM_BASE_URL = os.getenv("OCR_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/")
VLM_MODEL = os.getenv("OCR_MODEL", "glm-ocr")
VLM_API_KEY = os.getenv("OCR_API_KEY", "not-needed")
VLM_TIMEOUT = float(os.getenv("OCR_TIMEOUT", "120"))
PADDLE_LANG = os.getenv("OCR_LANG", "ch")
RENDER_SCALE = float(os.getenv("OCR_RENDER_SCALE", "2.0"))
MAX_PAGES = int(os.getenv("OCR_MAX_PAGES", "10"))
CACHE_DIR = Path(
    os.getenv("OCR_CACHE_DIR", str(Path(__file__).resolve().parent / "data" / "ocr"))
).expanduser()

# 提示词随模型而异：GLM-OCR 用 "Text Recognition:"，
# Unlimited-OCR / PaddleOCR-VL 等可能需要别的写法，用 OCR_PROMPT 覆盖。
VLM_PROMPT = os.getenv("OCR_PROMPT", "Text Recognition:")


@dataclass
class OcrOutcome:
    text: str
    backend: str
    pages: int
    from_cache: bool = False


# --- 后端探测 ---

_paddle_engine = None
_paddle_failed = False


def _paddle_available() -> bool:
    global _paddle_failed
    if _paddle_failed:
        return False
    # 只探测包是否存在，不真正 import（paddleocr 初始化很重）。
    if importlib.util.find_spec("paddleocr") is None:
        _paddle_failed = True
        return False
    return True


def _vlm_configured() -> bool:
    return bool(VLM_BASE_URL and VLM_MODEL)


def resolve_backend() -> str:
    """决定这次用哪个后端：vlm / paddle / none。"""

    if BACKEND == "none":
        return "none"
    if BACKEND in {"glm", "vlm"}:
        return "vlm" if _vlm_configured() else "none"
    if BACKEND == "paddle":
        return "paddle" if _paddle_available() else "none"

    # auto
    if _vlm_configured():
        return "vlm"
    if _paddle_available():
        return "paddle"
    return "none"


def available() -> bool:
    return resolve_backend() != "none"


def backend_name() -> str:
    return resolve_backend()


# --- 缓存 ---

def _cache_key(path: Path) -> str:
    stat = path.stat()
    raw = f"{path.resolve()}|{stat.st_size}|{int(stat.st_mtime)}|{resolve_backend()}|{MAX_PAGES}|{RENDER_SCALE}"
    return hashlib.sha1(raw.encode()).hexdigest()


def _cache_read(key: str) -> Optional[str]:
    target = CACHE_DIR / f"{key}.txt"
    if target.exists():
        try:
            return target.read_text(encoding="utf-8")
        except OSError:
            return None
    return None


def _cache_write(key: str, text: str) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (CACHE_DIR / f"{key}.txt").write_text(text, encoding="utf-8")
    except OSError as exc:
        logger.debug("OCR 缓存写入失败: %s", exc)


# --- 页面渲染 ---

def render_pdf_pages(path: Path, max_pages: int = MAX_PAGES, scale: float = RENDER_SCALE):
    """逐页渲染为 PNG 字节流。生成器，避免一次把整本 PDF 载入内存。"""

    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(str(path))
    try:
        total = len(document)
        for index in range(min(total, max_pages)):
            page = document[index]
            bitmap = page.render(scale=scale)
            image = bitmap.to_pil()
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            yield index + 1, buffer.getvalue()
    finally:
        document.close()


# --- VLM 后端（OpenAI 兼容视觉接口）---

def _vlm_ocr_image(png_bytes: bytes) -> str:
    import httpx

    payload = {
        "model": VLM_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VLM_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,"
                            + base64.b64encode(png_bytes).decode("ascii")
                        },
                    },
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": 4096,
    }

    with httpx.Client(timeout=VLM_TIMEOUT) as client:
        response = client.post(
            f"{VLM_BASE_URL}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {VLM_API_KEY}"},
        )
        response.raise_for_status()
        data = response.json()

    choices = data.get("choices") or []
    if not choices:
        return ""
    return (choices[0].get("message") or {}).get("content") or ""


# --- PaddleOCR（本地 CPU）---

def _get_paddle_engine():
    global _paddle_engine

    if _paddle_engine is not None:
        return _paddle_engine

    from paddleocr import PaddleOCR

    logger.info("初始化 PaddleOCR（首次会下载模型）")
    _paddle_engine = PaddleOCR(
        lang=PADDLE_LANG,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    return _paddle_engine


def _paddle_ocr_image(png_bytes: bytes) -> str:
    import numpy as np
    from PIL import Image

    engine = _get_paddle_engine()
    image = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    results = engine.predict(np.array(image))

    lines: list[str] = []
    for result in results:
        texts = None
        if hasattr(result, "get"):
            texts = result.get("rec_texts")
        if not texts:
            texts = getattr(result, "rec_texts", None)
        if texts:
            lines.extend(str(item) for item in texts)
    return "\n".join(lines)


# --- 对外入口 ---

def ocr_pdf(path: str | Path, max_pages: Optional[int] = None) -> OcrOutcome:
    """OCR 整个 PDF，返回带页码标记的文本。失败时返回空文本。

    后端可在过程中降级：vlm 服务没起时，第一页失败就切到 paddle 继续，
    而不是逐页刷失败日志、最后交白卷。
    """

    file_path = Path(path)
    if not file_path.exists():
        return OcrOutcome("", "none", 0)

    backend = resolve_backend()
    if backend == "none":
        return OcrOutcome("", "none", 0)

    page_limit = max_pages or MAX_PAGES
    key = _cache_key(file_path)
    cached = _cache_read(key)
    if cached is not None:
        return OcrOutcome(cached, backend, cached.count("[第"), from_cache=True)

    parts: list[str] = []
    pages_done = 0
    switched = False

    try:
        for page_no, png in render_pdf_pages(file_path, page_limit):
            try:
                text = _vlm_ocr_image(png) if backend == "vlm" else _paddle_ocr_image(png)
            except Exception as exc:
                if backend == "vlm" and not switched and _paddle_available():
                    logger.warning("VLM OCR 服务不可用(%s)，切换到 PaddleOCR", exc)
                    backend, switched = "paddle", True
                    try:
                        text = _paddle_ocr_image(png)
                    except Exception as exc2:
                        logger.warning("第 %d 页 OCR 失败(%s): %s", page_no, backend, exc2)
                        continue
                else:
                    logger.warning("第 %d 页 OCR 失败(%s): %s", page_no, backend, exc)
                    continue

            pages_done += 1
            if text and text.strip():
                parts.append(f"\n[第{page_no}页]\n{text.strip()}\n")
    except Exception as exc:
        logger.warning("PDF 渲染失败 %s: %s", file_path, exc)
        return OcrOutcome("", backend, 0)

    result = "".join(parts)
    if result.strip():
        _cache_write(key, result)
    logger.info(
        "OCR 完成: %s 共 %d 页, 产出 %d 字符 (后端 %s)",
        file_path.name,
        pages_done,
        len(result),
        backend,
    )
    return OcrOutcome(result, backend, pages_done)


__all__ = [
    "OcrOutcome",
    "available",
    "backend_name",
    "ocr_pdf",
    "render_pdf_pages",
    "resolve_backend",
]


def _main() -> None:
    """离线预计算： ``python ocr.py <pdf...> [--max-pages N]``。

    OCR 是重操作（PaddleOCR 在 CPU 上约 20 秒/页），建议提前跑一次把结果写入
    缓存，运行时直接命中，避免拖慢在线问答。
    """

    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="对扫描版 PDF 做 OCR 并写入缓存")
    parser.add_argument("paths", nargs="+", help="PDF 路径，或包含 PDF 的目录")
    parser.add_argument("--max-pages", type=int, default=None, help="每份文档最多处理多少页")
    parser.add_argument("--recursive", "-r", action="store_true", help="目录递归")
    parser.add_argument("--backend", default=None, choices=["vlm", "glm", "paddle", "none"],
                        help="临时指定后端（默认读 OCR_BACKEND）")
    parser.add_argument("--probe", type=int, default=None, metavar="PAGE",
                        help="只识别指定页码并把原始输出打印出来，用于确认模型/提示词是否匹配")
    args = parser.parse_args()

    if args.backend:
        global BACKEND
        BACKEND = args.backend

    targets: list[Path] = []
    for raw in args.paths:
        item = Path(raw)
        if item.is_dir():
            pattern = "**/*.pdf" if args.recursive else "*.pdf"
            targets.extend(sorted(item.glob(pattern)))
        elif item.exists():
            targets.append(item)
        else:
            logger.warning("跳过不存在的路径: %s", item)

    if not targets:
        logger.error("没有找到 PDF")
        raise SystemExit(1)

    if args.probe is not None:
        path = targets[0]
        backend = backend_name()
        logger.info("探针模式：后端 %s, 模型 %s, 提示词 %r", backend, VLM_MODEL, VLM_PROMPT)
        for page_no, png in render_pdf_pages(path, max_pages=args.probe):
            if page_no != args.probe:
                continue
            fn = _vlm_ocr_image if backend == "vlm" else _paddle_ocr_image
            print(f"--- 第 {page_no} 页原始输出 ---")
            print(fn(png))
        return

    logger.info("后端 %s，待处理 %d 个文件", backend_name(), len(targets))
    total_chars = 0
    for path in targets:
        outcome = ocr_pdf(path, max_pages=args.max_pages)
        total_chars += len(outcome.text)
        logger.info(
            "%s -> %d 页 / %d 字符%s",
            path.name,
            outcome.pages,
            len(outcome.text),
            "（来自缓存）" if outcome.from_cache else "",
        )

    logger.info("完成，合计 %d 字符；缓存目录 %s", total_chars, CACHE_DIR)


if __name__ == "__main__":
    _main()
