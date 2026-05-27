import os
import tempfile
import subprocess
from typing import Dict, List, Optional, Any, Union
from pathlib import Path

import pandas as pd
import pdfplumber
import PyPDF2

from utils.logger import logger
from utils.config import Config


class FileProcessor:
    """文件处理器基类"""
    
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.file_type = Path(file_path).suffix.lower()
        
    def process(self) -> Dict[str, Any]:
        """处理文件"""
        raise NotImplementedError
    
    def validate_file(self) -> bool:
        """验证文件"""
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"文件不存在: {self.file_path}")
        
        if not os.path.isfile(self.file_path):
            raise ValueError(f"不是文件: {self.file_path}")
        
        file_size = os.path.getsize(self.file_path)
        if file_size > Config.MAX_FILE_SIZE:
            raise ValueError(f"文件过大: {file_size} bytes")
        
        return True


class PDFProcessor(FileProcessor):
    """PDF 文件处理器"""
    
    def __init__(self, file_path: str):
        super().__init__(file_path)
        
    def process(self) -> Dict[str, Any]:
        """处理 PDF 文件"""
        self.validate_file()
        
        result = {
            "file_path": self.file_path,
            "file_type": "pdf",
            "pages": [],
            "metadata": {},
            "tables": []
        }
        
        try:
            # 使用 pdftotext 提取文本（最快）
            if Config.PDF_EXTRACT_METHOD == "pdftotext":
                text_content = self._extract_with_pdftotext()
                result["text_content"] = text_content
            
            # 使用 pdfplumber 提取详细内容
            detailed_content = self._extract_with_pdfplumber()
            result.update(detailed_content)
            
            logger.info(f"PDF 处理完成: {self.file_path}")
            
        except Exception as e:
            logger.error(f"PDF 处理失败: {str(e)}")
            raise
        
        return result
    
    def _extract_with_pdftotext(self) -> str:
        """使用 pdftotext 提取文本"""
        try:
            # 创建临时文件
            with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as temp_file:
                temp_path = temp_file.name
            
            # 执行 pdftotext 命令
            cmd = ["pdftotext", self.file_path, temp_path]
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                with open(temp_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # 清理临时文件
                os.unlink(temp_path)
                
                return content
            else:
                raise RuntimeError(f"pdftotext 执行失败: {result.stderr}")
                
        except FileNotFoundError:
            logger.warning("pdftotext 未安装，使用 pdfplumber 替代")
            return self._extract_text_with_pdfplumber()
    
    def _extract_with_pdfplumber(self) -> Dict[str, Any]:
        """使用 pdfplumber 提取详细内容"""
        result = {
            "pages": [],
            "metadata": {},
            "tables": []
        }
        
        with pdfplumber.open(self.file_path) as pdf:
            # 提取元数据
            result["metadata"] = pdf.metadata or {}
            
            # 逐页处理
            for page_num, page in enumerate(pdf.pages, 1):
                page_info = {
                    "page_number": page_num,
                    "text": page.extract_text() or "",
                    "width": page.width,
                    "height": page.height
                }
                
                # 提取表格
                tables = page.extract_tables()
                if tables:
                    page_info["tables"] = tables
                    result["tables"].extend([{
                        "page": page_num,
                        "table": table
                    } for table in tables])
                
                result["pages"].append(page_info)
        
        return result
    
    def _extract_text_with_pdfplumber(self) -> str:
        """使用 pdfplumber 提取纯文本"""
        text_parts = []
        
        with pdfplumber.open(self.file_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    text_parts.append(text)
        
        return "\n\n".join(text_parts)


class ExcelProcessor(FileProcessor):
    """Excel 文件处理器"""
    
    def __init__(self, file_path: str):
        super().__init__(file_path)
        
    def process(self) -> Dict[str, Any]:
        """处理 Excel 文件"""
        self.validate_file()
        
        result = {
            "file_path": self.file_path,
            "file_type": "excel",
            "sheets": [],
            "summary": {}
        }
        
        try:
            # 读取 Excel 文件
            excel_file = pd.ExcelFile(self.file_path)
            
            # 处理每个工作表
            for sheet_name in excel_file.sheet_names:
                sheet_data = self._process_sheet(excel_file, sheet_name)
                result["sheets"].append(sheet_data)
            
            # 生成摘要信息
            result["summary"] = self._generate_summary(result["sheets"])
            
            logger.info(f"Excel 处理完成: {self.file_path}")
            
        except Exception as e:
            logger.error(f"Excel 处理失败: {str(e)}")
            raise
        
        return result
    
    def _process_sheet(self, excel_file: pd.ExcelFile, sheet_name: str) -> Dict[str, Any]:
        """处理单个工作表"""
        # 读取前 N 行了解结构
        df = excel_file.parse(
            sheet_name=sheet_name,
            nrows=Config.EXCEL_READ_ROWS
        )
        
        sheet_info = {
            "sheet_name": sheet_name,
            "shape": df.shape,
            "columns": df.columns.tolist(),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "sample_data": df.head(10).to_dict('records'),
            "summary_stats": {}
        }
        
        # 生成数值列的统计信息
        numeric_cols = df.select_dtypes(include=['number']).columns
        if not numeric_cols.empty:
            sheet_info["summary_stats"] = df[numeric_cols].describe().to_dict()
        
        return sheet_info
    
    def _generate_summary(self, sheets: List[Dict[str, Any]]) -> Dict[str, Any]:
        """生成 Excel 文件摘要"""
        total_rows = sum(sheet["shape"][0] for sheet in sheets)
        total_cols = sum(sheet["shape"][1] for sheet in sheets)
        
        return {
            "total_sheets": len(sheets),
            "total_rows": total_rows,
            "total_columns": total_cols,
            "sheet_names": [sheet["sheet_name"] for sheet in sheets]
        }


class TextProcessor(FileProcessor):
    """文本文件处理器"""
    
    def __init__(self, file_path: str):
        super().__init__(file_path)
        
    def process(self) -> Dict[str, Any]:
        """处理文本文件"""
        self.validate_file()
        
        result = {
            "file_path": self.file_path,
            "file_type": "text",
            "content": "",
            "metadata": {}
        }
        
        try:
            # 读取文件内容
            with open(self.file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            result["content"] = content
            
            # 生成元数据
            result["metadata"] = {
                "file_size": len(content),
                "line_count": len(content.splitlines()),
                "encoding": "utf-8"
            }
            
            logger.info(f"文本文件处理完成: {self.file_path}")
            
        except UnicodeDecodeError:
            # 尝试其他编码
            try:
                with open(self.file_path, 'r', encoding='gbk') as f:
                    content = f.read()
                result["content"] = content
                result["metadata"]["encoding"] = "gbk"
            except Exception as e:
                logger.error(f"文本文件解码失败: {str(e)}")
                raise
        
        return result


class FileProcessorFactory:
    """文件处理器工厂"""
    
    @staticmethod
    def create_processor(file_path: str) -> FileProcessor:
        """创建文件处理器"""
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext == '.pdf':
            return PDFProcessor(file_path)
        elif file_ext in ['.xlsx', '.xls']:
            return ExcelProcessor(file_path)
        elif file_ext in ['.md', '.txt', '.csv', '.json']:
            return TextProcessor(file_path)
        else:
            raise ValueError(f"不支持的文件类型: {file_ext}")
    
    @staticmethod
    def get_supported_extensions() -> List[str]:
        """获取支持的文件扩展名"""
        return ['.pdf', '.xlsx', '.xls', '.md', '.txt', '.csv', '.json']


class FileProcessingEngine:
    """文件处理引擎"""
    
    def __init__(self):
        self.factory = FileProcessorFactory()
    
    def process_file(self, file_path: str) -> Dict[str, Any]:
        """处理单个文件"""
        try:
            processor = self.factory.create_processor(file_path)
            return processor.process()
        except Exception as e:
            logger.error(f"文件处理失败 {file_path}: {str(e)}")
            raise
    
    def batch_process(self, file_paths: List[str]) -> Dict[str, Any]:
        """批量处理文件"""
        results = {
            "processed_files": [],
            "failed_files": [],
            "total_files": len(file_paths)
        }
        
        for file_path in file_paths:
            try:
                result = self.process_file(file_path)
                results["processed_files"].append(result)
            except Exception as e:
                results["failed_files"].append({
                    "file_path": file_path,
                    "error": str(e)
                })
        
        results["success_count"] = len(results["processed_files"])
        results["failure_count"] = len(results["failed_files"])
        
        return results