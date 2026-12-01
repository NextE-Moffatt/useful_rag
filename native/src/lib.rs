//! 文档文本抽取的 Rust 实现。
//!
//! 只做两件事：把 PDF 抽成纯文本、把 Excel 抽成「工作表 -> 行 -> 单元格」。
//! 不做任何业务判断——质量不达标时由 Python 侧决定是否回退到原有解析器。

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

/// 抽取 PDF 全文。
///
/// pdf-extract 处理某些非 Identity-H 编码的字体时会 panic。panic 不能穿过 FFI
/// 边界，否则会变成 Python 侧捕不到的 PanicException，所以这里统一兜成普通异常。
#[pyfunction]
fn pdf_text(path: &str) -> PyResult<String> {
    let target = path.to_string();
    let outcome = catch_unwind(AssertUnwindSafe(|| pdf_extract::extract_text(&target)));

    match outcome {
        Ok(Ok(text)) => Ok(text),
        Ok(Err(err)) => Err(PyRuntimeError::new_err(format!("pdf_text failed: {err}"))),
        Err(_) => Err(PyRuntimeError::new_err(
            "pdf_text panicked: unsupported font encoding",
        )),
    }
}

/// 读取 Excel，返回 工作表名 -> 二维单元格文本。
#[pyfunction]
fn excel_sheets(path: &str) -> PyResult<HashMap<String, Vec<Vec<String>>>> {
    use calamine::{open_workbook_auto, Data, Reader};

    let target = path.to_string();
    let outcome = catch_unwind(AssertUnwindSafe(|| -> PyResult<HashMap<String, Vec<Vec<String>>>> {
        let mut workbook = open_workbook_auto(&target)
            .map_err(|err| PyRuntimeError::new_err(format!("open workbook failed: {err}")))?;

        let mut result = HashMap::new();
        let sheets = workbook.sheet_names().to_owned();

        for name in sheets {
            let range = match workbook.worksheet_range(&name) {
                Ok(range) => range,
                Err(_) => continue,
            };

            let rows: Vec<Vec<String>> = range
                .rows()
                .map(|row| {
                    row.iter()
                        .map(|cell| match cell {
                            Data::Empty => String::new(),
                            other => other.to_string(),
                        })
                        .collect()
                })
                .collect();

            result.insert(name, rows);
        }

        Ok(result)
    }));

    match outcome {
        Ok(inner) => inner,
        Err(_) => Err(PyRuntimeError::new_err("excel_sheets panicked")),
    }
}

/// 返回扩展版本，便于排查部署环境里加载的是哪个构建。
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn _ragnative(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(pdf_text, module)?)?;
    module.add_function(wrap_pyfunction!(excel_sheets, module)?)?;
    module.add_function(wrap_pyfunction!(version, module)?)?;
    Ok(())
}
