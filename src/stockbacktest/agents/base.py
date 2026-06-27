"""LLM agent 基类:封装 prompt 渲染 + LLM 调用 + 结构化输出校验 + 重试。"""
import json
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ValidationError

from stockbacktest.llm.provider import LLMProvider, LLMResponse, Message


class BaseAgent(ABC):
    """所有 LLM agent 的基类。

    子类需定义:
        - name: agent 名称(用于日志)
        - system_prompt: 系统提示词
        - run(): 业务逻辑,内部调用 _call()
    """

    name: str = "base"
    system_prompt: str = ""

    def __init__(self, provider: LLMProvider, model: str,
                 max_json_retries: int = 2):
        self.provider = provider
        self.model = model
        self.max_json_retries = max_json_retries
        self.last_response: LLMResponse | None = None

    @abstractmethod
    def run(self, *args, **kwargs) -> Any:
        """子类实现业务逻辑。"""

    def _call(
        self,
        input_text: str,
        output_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> BaseModel | str:
        """渲染 prompt → 调 LLM → 解析结构化输出。

        Args:
            input_text: 用户输入文本。
            output_schema: 期望输出的 Pydantic 模型;None 则返回原始字符串。
            temperature: 采样温度。

        Returns:
            若 output_schema 提供,返回解析后的模型实例;否则返回 content 字符串。
        """
        messages = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=input_text),
        ]

        last_err: Exception | None = None
        for attempt in range(self.max_json_retries + 1):
            self.last_response = self.provider.complete(
                messages=messages,
                model=self.model,
                temperature=temperature,
                response_format=output_schema,
            )
            if output_schema is None:
                return self.last_response.content
            try:
                data = json.loads(self.last_response.content)
                return output_schema.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e
                # 把错误反馈给 LLM 重试
                messages.append(Message(role="assistant",
                                        content=self.last_response.content))
                messages.append(Message(
                    role="user",
                    content=f"上一条响应无法解析为 JSON: {e}。请严格输出符合 schema 的 JSON。",
                ))

        raise ValueError(f"LLM 输出 JSON 解析失败({attempt+1} 次重试后): {last_err}")
