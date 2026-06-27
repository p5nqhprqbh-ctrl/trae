"""OpenAI provider(可选依赖,SDK 缺失时延迟报错)。"""
import time
from typing import Any

from stockbacktest.llm.provider import (
    LLMProvider, LLMResponse, Message, TokenUsage, ToolCall,
)


class OpenAIProvider(LLMProvider):
    """基于 openai SDK 的 provider。

    openai 为可选依赖;若未安装,首次 complete 时报错。
    测试中通过替换 _client 属性注入 mock。
    """

    def __init__(self, api_key: str, base_url: str | None = None,
                 max_retries: int = 3, retry_delay: float = 0.1):
        self._api_key = api_key
        self._base_url = base_url
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._client = self._build_client()

    def _build_client(self):
        try:
            from openai import OpenAI
        except ImportError:
            return None  # 延迟到 complete 时报错
        kwargs: dict[str, Any] = {"api_key": self._api_key}
        if self._base_url:
            kwargs["base_url"] = self._base_url
        return OpenAI(**kwargs)

    def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.2,
        response_format: type | None = None,
        tools: list[ToolCall] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if self._client is None:
            self._client = self._build_client()
            if self._client is None:
                raise ImportError(
                    "openai 未安装。请运行: pip install stockbacktest[llm-openai]"
                )

        msg_dicts = [{"role": m.role, "content": m.content} for m in messages]
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": msg_dicts,
            "temperature": temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if response_format is not None:
            # openai structured output(json_schema)
            kwargs["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                raw = self._client.chat.completions.create(**kwargs)
                return self._parse(raw)
            except Exception as e:
                last_err = e
                if attempt < self._max_retries - 1:
                    time.sleep(self._retry_delay * (2 ** attempt))
        raise last_err  # type: ignore[misc]

    def _parse(self, raw) -> LLMResponse:
        choice = raw.choices[0]
        content = choice.message.content or ""
        tool_calls = []
        # 简化:不解析 tool_calls(本期 agents 不强依赖)
        usage = raw.usage
        return LLMResponse(
            content=content,
            model=getattr(raw, "model", "openai"),
            usage=TokenUsage(
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            ),
            raw={"id": getattr(raw, "id", "")},
        )
