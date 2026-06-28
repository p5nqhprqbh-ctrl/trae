"""Ollama provider(本地模型,可选依赖)。"""
import time
from typing import Any

from stockbacktest.llm.provider import (
    LLMProvider, LLMResponse, Message, TokenUsage, ToolCall,
)


class OllamaProvider(LLMProvider):
    """基于 ollama SDK 的 provider(本地模型)。"""

    def __init__(self, host: str = "http://localhost:11434",
                 max_retries: int = 3, retry_delay: float = 0.1):
        self._host = host
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._client = self._build_client()

    def _build_client(self):
        try:
            import ollama
        except ImportError:
            return None
        return ollama.Client(host=self._host)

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
                    "ollama 未安装。请运行: pip install stockbacktest[llm-ollama]"
                )

        msg_dicts = [{"role": m.role, "content": m.content} for m in messages]
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": msg_dicts,
            "options": {"temperature": temperature},
        }
        if max_tokens is not None:
            kwargs["options"]["num_predict"] = max_tokens

        last_err: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                raw = self._client.chat(**kwargs)
                return self._parse(raw)
            except Exception as e:
                last_err = e
                if attempt < self._max_retries - 1:
                    time.sleep(self._retry_delay * (2 ** attempt))
        raise last_err  # type: ignore[misc]

    def _parse(self, raw) -> LLMResponse:
        content = ""
        msg = getattr(raw, "message", None)
        if msg is not None:
            content = getattr(msg, "content", "") or ""
        return LLMResponse(
            content=content,
            model=getattr(raw, "model", "ollama"),
            usage=TokenUsage(
                prompt_tokens=getattr(raw, "prompt_eval_count", 0) or 0,
                completion_tokens=getattr(raw, "eval_count", 0) or 0,
            ),
            raw={},
        )
