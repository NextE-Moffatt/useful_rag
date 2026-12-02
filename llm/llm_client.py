from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Optional

import httpx
import openai

from .config import LLMConfig


logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_CONNECT_TIMEOUT_SECONDS = 5.0
DEFAULT_MAX_RETRIES = 2


def _env_max_tokens() -> Optional[int]:
    """读取 LLM_MAX_TOKENS；未配置则返回 None，由服务端决定上限。"""

    raw = os.getenv("LLM_MAX_TOKENS", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        logger.warning("LLM_MAX_TOKENS 不是整数，忽略: %s", raw)
        return None
    return value if value > 0 else None


class LLMCaller:
    """LLM 调用模块，用于调用大模型 API。"""

    def __init__(
        self,
        model: str = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        test_on_init: bool = None,
    ):
        self.model = model or LLMConfig.get_model()
        self.base_url = base_url or LLMConfig.get_base_url()
        self.api_key = api_key or LLMConfig.get_api_key()
        self.test_on_init = (
            test_on_init if test_on_init is not None else LLMConfig.get_test_on_init()
        )

        self.init_error: Optional[str] = None
        self.last_finish_reason: str = ""
        self.last_error: Optional[str] = None
        self.client = self._initialize_client()

        if self.test_on_init and self.client:
            self._test_connection()

    def _initialize_client(self):
        """初始化 LLM 客户端（显式超时 + 有限重试）。"""

        key = self.api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            logger.error("未配置 LLM API Key，大模型调用不可用")
            self.init_error = "missing_api_key"
            return None

        try:
            client = openai.OpenAI(
                api_key=key,
                base_url=self.base_url,
                timeout=httpx.Timeout(
                    DEFAULT_TIMEOUT_SECONDS, connect=DEFAULT_CONNECT_TIMEOUT_SECONDS
                ),
                max_retries=DEFAULT_MAX_RETRIES,
            )
            logger.info("LLM 客户端初始化成功 - 模型: %s", self.model)
            return client
        except Exception as exc:
            logger.error("初始化 LLM 客户端失败: %s", exc)
            self.init_error = str(exc)
            return None

    def _test_connection(self) -> bool:
        try:
            response = self.call_llm("请回复 'Hello, LLM!'")
            if response:
                logger.info("大模型连接测试成功")
                return True
            logger.error("大模型连接测试失败: 无响应")
        except Exception as exc:
            logger.error("大模型连接测试失败: %s", exc)
        return False

    def call_llm(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> Optional[str]:

        if not self.client:
            logger.warning("LLM 客户端未初始化，跳过调用")
            return None

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        budget = max_tokens or _env_max_tokens()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if budget:
            payload["max_tokens"] = budget
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        try:
            response = self.client.chat.completions.create(**payload)
            choice = response.choices[0]
            self.last_finish_reason = choice.finish_reason or ""
            content = choice.message.content or ""

            if self.last_finish_reason == "length":
                logger.warning("模型输出被截断（finish_reason=length）")
                if budget:
                    payload["max_tokens"] = max(budget * 2, 4096)
                    logger.info("按 max_tokens=%s 重试一次", payload["max_tokens"])
                    response = self.client.chat.completions.create(**payload)
                    choice = response.choices[0]
                    self.last_finish_reason = choice.finish_reason or ""
                    content = choice.message.content or ""

            logger.debug(
                "LLM 调用成功 - 输入 %d 字符, 输出 %d 字符, finish=%s",
                len(prompt),
                len(content),
                self.last_finish_reason,
            )
            if not content.strip() and self.last_finish_reason == "length":
                self.last_error = "truncated"
            elif not content.strip():
                # JSON 模式下，无法识别为 JSON 的输出会被服务端替换成空格，
                # finish_reason 仍然是 stop——不能当成"模型答了空"。
                logger.warning("模型返回空白内容（JSON 模式吞掉了非 JSON 输出）")
                self.last_error = "blank_content"
            else:
                self.last_error = None
            return content
        except Exception as exc:
            logger.error("调用大模型失败: %s", exc)
            self.last_error = "call_failed"
            return None

    def is_available(self) -> bool:
        """客户端是否可用（用于调用前的前置判断，避免白跑一次检索）。"""

        return self.client is not None

    def load_prompt_from_file(self, file_path: str) -> Optional[str]:
        try:
            with open(file_path, "r", encoding="utf-8") as handle:
                return handle.read()
        except Exception as exc:
            logger.error("加载提示词文件失败 %s: %s", file_path, exc)
            return None

    def save_response_to_file(
        self,
        response: str,
        file_path: str,
        replacements: Optional[Dict[str, str]] = None,
    ) -> bool:
        try:
            content = response
            if replacements:
                for key, value in replacements.items():
                    content = content.replace(f"{{{key}}}", value)

            directory = os.path.dirname(file_path) or "."
            os.makedirs(directory, exist_ok=True)

            with open(file_path, "w", encoding="utf-8") as handle:
                handle.write(content)
            logger.info("响应已保存到 %s", file_path)
            return True
        except Exception as exc:
            logger.error("保存响应失败: %s", exc)
            return False

    def check_response_validity(self, response: str) -> bool:
        try:
            json.loads(self._clean_response(response))
            return True
        except json.JSONDecodeError:
            logger.warning("响应不是有效的 JSON")
            return False
        except Exception as exc:
            logger.error("校验响应失败: %s", exc)
            return False

    @staticmethod
    def _clean_response(response: str) -> str:
        cleaned = response.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:].strip()
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:].strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
        return cleaned


_llm_caller: Optional[LLMCaller] = None


def get_llm_caller() -> LLMCaller:
    """进程内单例：复用连接，避免每个请求都新建客户端。"""

    global _llm_caller
    if _llm_caller is None:
        _llm_caller = LLMCaller()
    return _llm_caller
