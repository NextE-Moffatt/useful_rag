"""对比原生扩展与纯 Python 抽取的耗时与质量。

用法（需要先构建并安装扩展）：

    cd native && maturin build --release --out dist
    pip install dist/*.whl
    python native/bench.py
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import extractors  # noqa: E402

CJK = re.compile(r"[\u4e00-\u9fff]")
KB = REPO_ROOT / "knowledge"


def timeit(func, *args, repeat: int = 3) -> tuple[float, object]:
    best = float("inf")
    result = None
    for _ in range(repeat):
        started = time.perf_counter()
        result = func(*args)
        best = min(best, time.perf_counter() - started)
    return best, result


def bench_pdf() -> None:
    files = sorted(KB.rglob("*.pdf"))
    if not files:
        print("未找到 PDF 样例")
        return

    print(f"{'文件':<40}{'大小':>8}{'Rust':>9}{'Python':>9}{'加速':>7}  备注")
    print("-" * 84)
    total_rust = total_py = 0.0
    fallback = 0

    for path in files:
        try:
            native_t, native_text = timeit(extractors._ragnative.pdf_text, str(path))
        except BaseException as exc:  # noqa: BLE001 - 原生失败要走回退
            fallback += 1
            native_t, native_text = 0.0, ""
            note = f"原生失败({type(exc).__name__})"
        else:
            note = ""
            if len((native_text or "").strip()) < 20:
                note = "原生结果为空"

        py_t, py_text = timeit(extractors._pdf_text_python, path, repeat=1)
        speedup = (py_t / native_t) if native_t else 0
        total_rust += native_t
        total_py += py_t
        size_mb = path.stat().st_size / 1024 / 1024
        print(
            f"{path.name[:38]:<40}{size_mb:7.1f}M{native_t:8.2f}s{py_t:8.2f}s"
            f"{speedup:6.1f}x  {note}"
        )

        if native_text:
            native_cjk = len(CJK.findall(native_text))
            py_cjk = len(CJK.findall(re.sub(r"\[第\d+页\]", "", py_text or "")))
            if native_cjk != py_cjk:
                print(f"    ! 汉字数不一致: rust={native_cjk} python={py_cjk}")

    print("-" * 84)
    print(
        f"{'合计':<40}{'':>8}{total_rust:8.2f}s{total_py:8.2f}s"
        f"{(total_py / total_rust if total_rust else 0):6.1f}x"
        f"  原生失败 {fallback}/{len(files)}（这些文件自动回退 Python）"
    )


def bench_excel() -> None:
    files = sorted((KB / "E-commerce Data").glob("*.xlsx"))
    if not files:
        return

    print(f"\n{'文件':<28}{'calamine':>12}{'pandas':>12}{'加速':>8}")
    print("-" * 62)
    for path in files:
        native_t, _ = timeit(extractors._ragnative.excel_sheets, str(path))
        py_t, _ = timeit(_excel_pandas, path)
        print(
            f"{path.name:<28}{native_t * 1000:10.1f}ms{py_t * 1000:9.1f}ms"
            f"{(py_t / native_t if native_t else 0):7.1f}x"
        )


def _excel_pandas(path: Path):
    import pandas as pd

    return pd.read_excel(path, sheet_name=None, header=None, dtype=str)


if __name__ == "__main__":
    if not extractors.native_available():
        print("未检测到原生扩展，只能报告 Python 路径耗时。\n")

    bench_pdf()
    bench_excel()
