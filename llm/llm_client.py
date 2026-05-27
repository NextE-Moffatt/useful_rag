import os
import openai
import json
from typing import Optional, Dict, Any

from .config import LLMConfig


class LLMCaller:
    """LLM 调用模块，用于调用大模型 API"""

    def __init__(self,
                model: str = None,
                base_url: Optional[str] = None,
                api_key: Optional[str] = None,
                test_on_init: bool = None):
        """初始化 LLM 调用器
        
        Args:
            model: 模型名称
            base_url: 基础 URL
            api_key: API 密钥
            test_on_init: 是否在初始化时进行测试调用
        """
        self.model = model or LLMConfig.get_model()
        self.base_url = base_url or LLMConfig.get_base_url()
        self.api_key = api_key or LLMConfig.get_api_key()
        self.test_on_init = test_on_init if test_on_init is not None else LLMConfig.get_test_on_init()
        
        self.client = self._initialize_client()
        
        # 在初始化时进行测试调用
        if self.test_on_init and self.client:
            self._test_connection()

    def _initialize_client(self):
        """初始化 LLM 客户端"""
        try:
            client = openai.OpenAI(
                api_key=self.api_key or os.environ.get("OPENAI_API_KEY"),
                base_url=self.base_url
            )
            print("LLM 客户端初始化成功")
            return client
        except Exception as e:
            print(f"初始化 LLM 客户端时出错: {e}")
            return None

    def _test_connection(self):
        """测试大模型连接"""
        print("正在测试大模型连接...")
        
        try:
            # 简单的测试调用
            test_prompt = "请回复 'Hello, LLM!'"
            response = self.call_llm(test_prompt)
            
            if response:
                print(f"✅ 大模型连接测试成功")
                print(f"   模型响应: {response}")
                return True
            else:
                print("❌ 大模型连接测试失败: 无响应")
                return False
                
        except Exception as e:
            print(f"❌ 大模型连接测试失败: {e}")
            return False

    def call_llm(self, prompt: str, system_prompt: Optional[str] = None) -> Optional[str]:
        """调用大模型
        
        Args:
            prompt: 用户提示词
            system_prompt: 系统提示词
            
        Returns:
            大模型的响应
        """
        if not self.client:
            print("LLM 客户端未初始化，无法调用大模型")
            return None

        try:
            messages = []
            
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            
            messages.append(
                {
                    "role": "user",
                    "content": prompt,
                    "enable_thinking": False, 
                    "response_format": "json_object"})
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"调用大模型时出错: {e}")
            return None

    def load_prompt_from_file(self, file_path: str) -> Optional[str]:
        """从外部文件加载提示词
        
        Args:
            file_path: 提示词文件路径
            
        Returns:
            提示词内容
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            print(f"加载提示词文件时出错: {e}")
            return None

    def save_response_to_file(self, response: str, file_path: str, replacements: Optional[Dict[str, str]] = None) -> bool:
        """保存响应到外部文件，并替换特定参数
        
        Args:
            response: 响应内容
            file_path: 保存路径
            replacements: 要替换的参数字典
            
        Returns:
            是否保存成功
        """
        try:
            content = response
            if replacements:
                for key, value in replacements.items():
                    content = content.replace(f"{{{key}}}", value)
            
            # 确保目录存在
            os.makedirs(os.path.dirname(file_path) if os.path.dirname(file_path) else '.', exist_ok=True)
            
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"响应已保存到 {file_path}")
            return True
        except Exception as e:
            print(f"保存响应时出错: {e}")
            return False

    def check_response_validity(self, response: str) -> bool:
        """检查响应是否有效
        
        Args:
            response: 响应内容
            
        Returns:
            是否有效
        """
        try:
            # 清理响应内容，移除代码块标记
            cleaned_response = self._clean_response(response)
            
            # 尝试解析为 JSON
            json.loads(cleaned_response)
            return True
        except json.JSONDecodeError:
            print("响应不是有效的 JSON 格式")
            print(f"响应内容: {response}")
            return False
        except Exception as e:
            print(f"检查响应时出错: {e}")
            return False

    def _clean_response(self, response: str) -> str:
        """清理响应内容，移除代码块标记
        
        Args:
            response: 原始响应内容
            
        Returns:
            清理后的响应内容
        """
        # 移除代码块标记
        cleaned = response.strip()
        
        # 移除开头的 ```json 标记
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:].strip()
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:].strip()
            
        # 移除结尾的 ``` 标记
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
            
        return cleaned


