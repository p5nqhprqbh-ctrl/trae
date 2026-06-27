# 股票回测系统 - LLM 抽象与沙箱实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建多 provider LLM 抽象层(OpenAI/Anthropic/Ollama 统一接口)与策略代码沙箱(AST 白名单校验 + DryRun 执行),为后续 LLM agents 提供安全可控的代码执行能力。

**Architecture:** LLMProvider 抽象统一 3 个 provider 的 `complete` 接口,MockLLMProvider 供测试。BaseAgent 封装 prompt 渲染 + LLM 调用 + 结构化输出校验。沙箱分两层:ASTValidator 静态检查导入白名单,DryRunRunner 用 Backtester 跑小规模回测验证策略可执行。所有真实 LLM/SDK 调用在测试中用 mock。

**Tech Stack:** Python 3.11+、pydantic v2、httpx(多 provider 共用 HTTP)、openai/anthropic/ollama(可选 SDK)、Plan 1 的 engine 模块。

---

## 范围说明

本计划是 5 计划系列的**第 2 个**。依赖 Plan 1(已完成)的 `Backtester`、`Strategy`、`models/`。本计划**不涉及**具体 agents(Planner/Coder/Analyst/Reporter,在 Plan 3)与编排(Plan 4)。

## File Structure

```
src/stockbacktest/
├── llm/                         # 新增
│   ├── __init__.py
│   ├── provider.py              # LLMProvider 抽象 + Message/Response/Tool 模型
│   ├── factory.py               # LLMProviderFactory
│   └── providers/
│       ├── __init__.py
│       ├── mock.py              # MockLLMProvider(测试核心)
│       ├── openai.py            # OpenAIProvider
│       ├── anthropic.py         # AnthropicProvider
│       └── ollama.py            # OllamaProvider
├── agents/                      # 新增
│   ├── __init__.py
│   └── base.py                  # BaseAgent
└── sandbox/                     # 新增
    ├── __init__.py
    ├── validator.py             # ASTValidator(白名单)
    └── runner.py                 # DryRunRunner(用 Backtester)
tests/
├── unit/
│   ├── test_llm_provider.py     # 抽象 + 消息模型
│   ├── test_llm_mock.py
│   ├── test_llm_openai.py
│   ├── test_llm_anthropic.py
│   ├── test_llm_ollama.py
│   ├── test_llm_factory.py
│   ├── test_agent_base.py
│   ├── test_sandbox_validator.py
│   └── test_sandbox_runner.py
└── integration/
    └── test_sandbox_pipeline.py  # Validator + Runner 综合校验
```

**文件职责边界**:
- `llm/provider.py`:纯数据模型 + ABC,无 SDK 依赖,任何 provider 实现可替换。
- `llm/providers/*.py`:各 provider 独立,仅其文件 import 对应 SDK;互不依赖。
- `llm/providers/mock.py`:测试基础设施,按脚本返回预设响应。
- `agents/base.py`:复用 LLMProvider,封装 prompt + 结构化输出,为 Plan 3 的 4 个 agent 提供基类。
- `sandbox/validator.py`:静态 AST 检查,纯函数,毫秒级。
- `sandbox/runner.py`:动态执行,用 Plan 1 的 Backtester + 小规模数据 DryRun。

---

## Task 1: 目录结构与依赖更新

**Files:**
- Modify: `pyproject.toml`
- Create: `src/stockbacktest/llm/__init__.py`、`src/stockbacktest/llm/providers/__init__.py`、`src/stockbacktest/agents/__init__.py`、`src/stockbacktest/sandbox/__init__.py`

- [ ] **Step 1: 更新 `pyproject.toml` 增加可选依赖**

读取 `/workspace/pyproject.toml`,在 `[project.optional-dependencies]` 节增加 llm provider 与 httpx。修改后的 `[project.optional-dependencies]` 段应为:

```toml
[project.optional-dependencies]
dev = ["pytest>=8.0", "pytest-cov", "ruff>=0.4", "mypy>=1.10"]
http = ["httpx>=0.27"]
llm-openai = ["openai>=1.30"]
llm-anthropic = ["anthropic>=0.30"]
llm-ollama = ["ollama>=0.3"]
```

- [ ] **Step 2: 创建 4 个空 `__init__.py`**

`src/stockbacktest/llm/__init__.py`:
```python
```

`src/stockbacktest/llm/providers/__init__.py`:
```python
```

`src/stockbacktest/agents/__init__.py`:
```python
```

`src/stockbacktest/sandbox/__init__.py`:
```python
```

- [ ] **Step 3: 安装 httpx**

Run: `pip install httpx`
Expected: 安装成功(供各 provider 共用 HTTP 客户端;真实 SDK 为可选)。

- [ ] **Step 4: 验证目录结构**

Run: `python -c "from stockbacktest import llm, agents, sandbox; print('OK')"`
Expected: 输出 `OK`

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/stockbacktest/llm src/stockbacktest/agents src/stockbacktest/sandbox
git commit -m "chore: scaffold llm/agents/sandbox package structure"
```

---

## Task 2: LLM 消息与响应模型

**Files:**
- Create: `src/stockbacktest/llm/provider.py`
- Test: `tests/unit/test_llm_provider.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_llm_provider.py`:
```python
import pytest
from pydantic import ValidationError
from stockbacktest.llm.provider import (
    Message, LLMResponse, ToolCall, TokenUsage,
)


def test_message_user():
    m = Message(role="user", content="hello")
    assert m.role == "user"
    assert m.content == "hello"


def test_message_rejects_empty_content():
    with pytest.raises(ValidationError):
        Message(role="user", content="")


def test_message_rejects_invalid_role():
    with pytest.raises(ValidationError):
        Message(role="assistant_xxx", content="hi")


def test_token_usage():
    u = TokenUsage(prompt_tokens=100, completion_tokens=50)
    assert u.total_tokens == 150


def test_llm_response_basic():
    r = LLMResponse(
        content="hello back",
        model="gpt-4o-mini",
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
        raw={"id": "abc"},
    )
    assert r.content == "hello back"
    assert r.usage.total_tokens == 15


def test_tool_call():
    tc = ToolCall(name="get_price", arguments={"symbol": "000001.SZ"})
    assert tc.name == "get_price"
    assert tc.arguments["symbol"] == "000001.SZ"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_llm_provider.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/llm/provider.py`:
```python
"""LLM 消息、响应与工具调用数据模型。"""
from typing import Any, Literal

from pydantic import BaseModel, field_validator


class Message(BaseModel):
    """聊天消息。"""
    role: Literal["system", "user", "assistant", "tool"]
    content: str

    @field_validator("content")
    @classmethod
    def _nonempty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("content 不能为空")
        return v


class TokenUsage(BaseModel):
    """token 用量。"""
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ToolCall(BaseModel):
    """工具调用请求(LLM 期望调用某工具)。"""
    name: str
    arguments: dict[str, Any] = {}


class LLMResponse(BaseModel):
    """LLM 完成响应。"""
    content: str
    model: str
    usage: TokenUsage
    tool_calls: list[ToolCall] = []
    raw: dict[str, Any] = {}      # 原始 provider 响应,供调试
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_llm_provider.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/llm/provider.py tests/unit/test_llm_provider.py
git commit -m "feat(llm): add Message/LLMResponse/ToolCall/TokenUsage models"
```

---

## Task 3: LLMProvider 抽象基类

**Files:**
- Modify: `src/stockbacktest/llm/provider.py`
- Test: `tests/unit/test_llm_provider.py`(追加)

- [ ] **Step 1: 追加失败测试**

在 `tests/unit/test_llm_provider.py` 末尾追加:
```python
import inspect
from stockbacktest.llm.provider import LLMProvider
from pydantic import BaseModel as PydBaseModel


class _DummySchema(PydBaseModel):
    answer: str


def test_llm_provider_is_abstract():
    import abc
    assert inspect.isabstract(LLMProvider)
    with pytest.raises(TypeError):
        LLMProvider()  # type: ignore[abstract]


def test_llm_provider_has_complete_method():
    assert hasattr(LLMProvider, "complete")
    sig = inspect.signature(LLMProvider.complete)
    params = list(sig.parameters)
    # 子类需实现 complete(messages, model, ...)
    assert "messages" in params
    assert "model" in params
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_llm_provider.py -v -k "abstract or complete_method"`
Expected: FAIL with `ImportError: cannot import name 'LLMProvider'`

- [ ] **Step 3: 实现抽象基类**

在 `src/stockbacktest/llm/provider.py` 末尾追加:
```python
from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """LLM provider 统一接口。屏蔽 OpenAI/Anthropic/Ollama 差异。

    所有 agent 通过此接口调用 LLM,便于切换 provider 与测试 mock。
    """

    @abstractmethod
    def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.2,
        response_format: type[BaseModel] | None = None,
        tools: list[ToolCall] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """调用 LLM,返回响应。

        Args:
            messages: 聊天消息列表。
            model: 模型名(如 "gpt-4o-mini")。
            temperature: 采样温度,默认 0.2(平衡确定性与创造性)。
            response_format: 若提供,期望结构化输出(Pydantic 模型)。
            tools: 可用工具列表(本期不强制实现)。
            max_tokens: 最大输出 token 数。

        Returns:
            LLMResponse: 含 content 与 token 用量。
        """
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_llm_provider.py -v`
Expected: 8 passed(原 6 + 新 2)

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/llm/provider.py tests/unit/test_llm_provider.py
git commit -m "feat(llm): add LLMProvider abstract base class"
```

---

## Task 4: MockLLMProvider(测试基础设施)

**Files:**
- Create: `src/stockbacktest/llm/providers/mock.py`
- Test: `tests/unit/test_llm_mock.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_llm_mock.py`:
```python
import pytest
from stockbacktest.llm.provider import LLMProvider, Message, LLMResponse, TokenUsage
from stockbacktest.llm.providers.mock import MockLLMProvider


def test_mock_is_llm_provider():
    m = MockLLMProvider()
    assert isinstance(m, LLMProvider)


def test_mock_returns_preset_response():
    preset = LLMResponse(
        content="hello world",
        model="mock-1",
        usage=TokenUsage(prompt_tokens=5, completion_tokens=3),
    )
    m = MockLLMProvider(responses=[preset])
    msgs = [Message(role="user", content="hi")]
    resp = m.complete(msgs, model="mock-1")
    assert resp.content == "hello world"
    assert resp.usage.total_tokens == 8


def test_mock_returns_responses_in_order():
    r1 = LLMResponse(content="first", model="m",
                     usage=TokenUsage(prompt_tokens=1, completion_tokens=1))
    r2 = LLMResponse(content="second", model="m",
                     usage=TokenUsage(prompt_tokens=1, completion_tokens=1))
    m = MockLLMProvider(responses=[r1, r2])
    msgs = [Message(role="user", content="x")]
    assert m.complete(msgs, "m").content == "first"
    assert m.complete(msgs, "m").content == "second"


def test_mock_raises_when_no_responses_left():
    m = MockLLMProvider(responses=[])
    msgs = [Message(role="user", content="x")]
    with pytest.raises(RuntimeError, match="No more mock responses"):
        m.complete(msgs, "m")


def test_mock_records_call_history():
    r = LLMResponse(content="ok", model="m",
                    usage=TokenUsage(prompt_tokens=1, completion_tokens=1))
    m = MockLLMProvider(responses=[r, r])
    m.complete([Message(role="user", content="a")], "m", temperature=0.5)
    m.complete([Message(role="user", content="b")], "m", temperature=0.7)
    assert len(m.calls) == 2
    assert m.calls[0].messages[0].content == "a"
    assert m.calls[0].temperature == 0.5
    assert m.calls[1].messages[0].content == "b"


def test_mock_default_response_when_no_preset():
    """无预设时返回一个简单默认响应,便于快速搭建测试。"""
    m = MockLLMProvider()
    resp = m.complete([Message(role="user", content="x")], "m")
    assert resp.content == ""
    assert resp.model == "mock"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_llm_mock.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/llm/providers/mock.py`:
```python
"""MockLLMProvider:按预设脚本返回响应,供测试。CI 中绝不调真实 LLM。"""
from dataclasses import dataclass, field
from typing import Any

from stockbacktest.llm.provider import (
    LLMProvider, LLMResponse, Message, TokenUsage, ToolCall,
)


@dataclass
class _MockCall:
    """记录一次 mock 调用,供断言。"""
    messages: list[Message]
    model: str
    temperature: float
    response_format: Any
    tools: Any
    max_tokens: int | None


class MockLLMProvider(LLMProvider):
    """按预设脚本返回响应的 mock provider。

    用法:
        m = MockLLMProvider(responses=[resp1, resp2])
        # 前两次 complete 返回 resp1, resp2
        # 第三次若无响应,返回空默认(或抛 RuntimeError,取决于 strict)
    """

    def __init__(self, responses: list[LLMResponse] | None = None,
                 strict: bool = False):
        self._responses = list(responses) if responses else []
        self._strict = strict
        self.calls: list[_MockCall] = []

    def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.2,
        response_format: type | None = None,
        tools: list[ToolCall] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append(_MockCall(
            messages=list(messages), model=model, temperature=temperature,
            response_format=response_format, tools=tools, max_tokens=max_tokens,
        ))
        if self._responses:
            return self._responses.pop(0)
        if self._strict:
            raise RuntimeError("No more mock responses")
        return LLMResponse(
            content="", model="mock",
            usage=TokenUsage(prompt_tokens=0, completion_tokens=0),
        )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_llm_mock.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/llm/providers/mock.py tests/unit/test_llm_mock.py
git commit -m "feat(llm): add MockLLMProvider for testing"
```

---

## Task 5: OpenAIProvider

**Files:**
- Create: `src/stockbacktest/llm/providers/openai.py`
- Test: `tests/unit/test_llm_openai.py`

- [ ] **Step 1: 写失败测试(用 mock SDK,不调真实 API)**

`tests/unit/test_llm_openai.py`:
```python
import json
from unittest.mock import MagicMock, patch
import pytest
from stockbacktest.llm.provider import LLMResponse, Message
from stockbacktest.llm.providers.openai import OpenAIProvider


def _fake_openai_response(content="hi", pt=10, ct=5):
    """构造一个假 OpenAI 响应对象(模仿 openai SDK 返回结构)。"""
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    resp.choices[0].message.tool_calls = None
    resp.model = "gpt-4o-mini"
    resp.usage = MagicMock(prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct)
    return resp


def test_openai_provider_is_llm_provider():
    from stockbacktest.llm.provider import LLMProvider
    p = OpenAIProvider(api_key="sk-test")
    assert isinstance(p, LLMProvider)


def test_openai_provider_calls_chat_completions():
    p = OpenAIProvider(api_key="sk-test")
    fake = _fake_openai_response(content="hello")
    p._client = MagicMock()
    p._client.chat.completions.create.return_value = fake

    resp = p.complete(
        messages=[Message(role="user", content="hi")],
        model="gpt-4o-mini",
        temperature=0.3,
    )
    assert resp.content == "hello"
    assert resp.usage.total_tokens == 15
    p._client.chat.completions.create.assert_called_once()
    call_kwargs = p._client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "gpt-4o-mini"
    assert call_kwargs["temperature"] == 0.3
    assert call_kwargs["messages"][0]["role"] == "user"


def test_openai_provider_retries_on_failure():
    p = OpenAIProvider(api_key="sk-test", max_retries=3)
    p._client = MagicMock()
    p._client.chat.completions.create.side_effect = [
        RuntimeError("timeout"),
        RuntimeError("timeout"),
        _fake_openai_response(content="ok"),
    ]
    resp = p.complete([Message(role="user", content="x")], "gpt-4o-mini")
    assert resp.content == "ok"
    assert p._client.chat.completions.create.call_count == 3


def test_openai_provider_raises_after_max_retries():
    p = OpenAIProvider(api_key="sk-test", max_retries=2)
    p._client = MagicMock()
    p._client.chat.completions.create.side_effect = RuntimeError("always fails")
    with pytest.raises(RuntimeError, match="always fails"):
        p.complete([Message(role="user", content="x")], "gpt-4o-mini")
    assert p._client.chat.completions.create.call_count == 2
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_llm_openai.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/llm/providers/openai.py`:
```python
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
        except ImportError as e:
            raise ImportError(
                "openai 未安装。请运行: pip install stockbacktest[llm-openai]"
            ) from e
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
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_llm_openai.py -v`
Expected: 4 passed

> 注:若环境未装 openai,`_build_client` 会失败。测试通过替换 `p._client` 绕过。需确保 `__init__` 在 SDK 缺失时不立即崩溃——下面调整 `_build_client` 在 ImportError 时返回 None,complete 时再检查。

若测试因 `ImportError` 失败,修改 `_build_client`:
```python
    def _build_client(self):
        try:
            from openai import OpenAI
        except ImportError:
            return None  # 延迟到 complete 时报错
        kwargs: dict[str, Any] = {"api_key": self._api_key}
        if self._base_url:
            kwargs["base_url"] = self._base_url
        return OpenAI(**kwargs)
```

并在 `complete` 方法开头加:
```python
        if self._client is None:
            self._client = self._build_client()
            if self._client is None:
                raise ImportError("openai 未安装。请运行: pip install stockbacktest[llm-openai]")
```

重新运行测试直到通过。

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/llm/providers/openai.py tests/unit/test_llm_openai.py
git commit -m "feat(llm): add OpenAIProvider with retry and structured output"
```

---

## Task 6: AnthropicProvider

**Files:**
- Create: `src/stockbacktest/llm/providers/anthropic.py`
- Test: `tests/unit/test_llm_anthropic.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_llm_anthropic.py`:
```python
from unittest.mock import MagicMock
import pytest
from stockbacktest.llm.provider import LLMProvider, Message
from stockbacktest.llm.providers.anthropic import AnthropicProvider


def _fake_anthropic_response(content="hi", pt=10, ct=5):
    resp = MagicMock()
    resp.content = [MagicMock(text=content)]
    resp.model = "claude-3-5-sonnet"
    resp.usage = MagicMock(input_tokens=pt, output_tokens=ct)
    return resp


def test_anthropic_provider_is_llm_provider():
    p = AnthropicProvider(api_key="sk-ant-test")
    assert isinstance(p, LLMProvider)


def test_anthropic_provider_calls_messages_create():
    p = AnthropicProvider(api_key="sk-ant-test")
    p._client = MagicMock()
    p._client.messages.create.return_value = _fake_anthropic_response(content="hello")

    resp = p.complete(
        messages=[Message(role="user", content="hi")],
        model="claude-3-5-sonnet",
        temperature=0.4,
    )
    assert resp.content == "hello"
    p._client.messages.create.assert_called_once()
    kwargs = p._client.messages.create.call_args.kwargs
    assert kwargs["model"] == "claude-3-5-sonnet"
    # Anthropic: system 消息单独传
    assert "system" not in kwargs or kwargs.get("system") is None


def test_anthropic_provider_extracts_system_message():
    p = AnthropicProvider(api_key="sk-ant-test")
    p._client = MagicMock()
    p._client.messages.create.return_value = _fake_anthropic_response()

    p.complete(
        messages=[
            Message(role="system", content="you are helpful"),
            Message(role="user", content="hi"),
        ],
        model="claude-3-5-sonnet",
    )
    kwargs = p._client.messages.create.call_args.kwargs
    assert kwargs["system"] == "you are helpful"
    # user 消息进入 messages
    assert kwargs["messages"][0]["role"] == "user"


def test_anthropic_provider_retries():
    p = AnthropicProvider(api_key="sk-ant-test", max_retries=2)
    p._client = MagicMock()
    p._client.messages.create.side_effect = [
        RuntimeError("err"),
        _fake_anthropic_response(content="ok"),
    ]
    resp = p.complete([Message(role="user", content="x")], "claude-3-5-sonnet")
    assert resp.content == "ok"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_llm_anthropic.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/llm/providers/anthropic.py`:
```python
"""Anthropic provider(可选依赖)。"""
import time
from typing import Any

from stockbacktest.llm.provider import (
    LLMProvider, LLMResponse, Message, TokenUsage, ToolCall,
)


class AnthropicProvider(LLMProvider):
    """基于 anthropic SDK 的 provider。system 消息单独传。"""

    def __init__(self, api_key: str, max_retries: int = 3,
                 retry_delay: float = 0.1):
        self._api_key = api_key
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._client = self._build_client()

    def _build_client(self):
        try:
            from anthropic import Anthropic
        except ImportError:
            return None
        return Anthropic(api_key=self._api_key)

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
                    "anthropic 未安装。请运行: pip install stockbacktest[llm-anthropic]"
                )

        # 分离 system 与对话消息
        system_msgs = [m for m in messages if m.role == "system"]
        convo = [m for m in messages if m.role != "system"]
        system_text = "\n".join(m.content for m in system_msgs) if system_msgs else None

        msg_dicts = [{"role": m.role, "content": m.content} for m in convo]
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": msg_dicts,
            "temperature": temperature,
            "max_tokens": max_tokens or 1024,
        }
        if system_text:
            kwargs["system"] = system_text

        last_err: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                raw = self._client.messages.create(**kwargs)
                return self._parse(raw)
            except Exception as e:
                last_err = e
                if attempt < self._max_retries - 1:
                    time.sleep(self._retry_delay * (2 ** attempt))
        raise last_err  # type: ignore[misc]

    def _parse(self, raw) -> LLMResponse:
        # anthropic: content 是 list of content block
        content_blocks = getattr(raw, "content", [])
        text = ""
        for block in content_blocks:
            if hasattr(block, "text"):
                text += block.text
        usage = raw.usage
        return LLMResponse(
            content=text,
            model=getattr(raw, "model", "anthropic"),
            usage=TokenUsage(
                prompt_tokens=getattr(usage, "input_tokens", 0) or 0,
                completion_tokens=getattr(usage, "output_tokens", 0) or 0,
            ),
            raw={"id": getattr(raw, "id", "")},
        )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_llm_anthropic.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/llm/providers/anthropic.py tests/unit/test_llm_anthropic.py
git commit -m "feat(llm): add AnthropicProvider with system message handling"
```

---

## Task 7: OllamaProvider

**Files:**
- Create: `src/stockbacktest/llm/providers/ollama.py`
- Test: `tests/unit/test_llm_ollama.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_llm_ollama.py`:
```python
from unittest.mock import MagicMock
import pytest
from stockbacktest.llm.provider import LLMProvider, Message
from stockbacktest.llm.providers.ollama import OllamaProvider


def _fake_ollama_response(content="hi", pt=10, ct=5):
    resp = MagicMock()
    resp.message = MagicMock(content=content)
    resp.model = "qwen2.5"
    resp.prompt_eval_count = pt
    resp.eval_count = ct
    return resp


def test_ollama_provider_is_llm_provider():
    p = OllamaProvider(host="http://localhost:11434")
    assert isinstance(p, LLMProvider)


def test_ollama_provider_calls_chat():
    p = OllamaProvider(host="http://localhost:11434")
    p._client = MagicMock()
    p._client.chat.return_value = _fake_ollama_response(content="hello")

    resp = p.complete(
        messages=[Message(role="user", content="hi")],
        model="qwen2.5",
        temperature=0.3,
    )
    assert resp.content == "hello"
    assert resp.usage.total_tokens == 15
    p._client.chat.assert_called_once()
    kwargs = p._client.chat.call_args.kwargs
    assert kwargs["model"] == "qwen2.5"
    assert kwargs["messages"][0]["role"] == "user"


def test_ollama_provider_retries():
    p = OllamaProvider(host="http://localhost:11434", max_retries=2)
    p._client = MagicMock()
    p._client.chat.side_effect = [
        RuntimeError("conn refused"),
        _fake_ollama_response(content="ok"),
    ]
    resp = p.complete([Message(role="user", content="x")], "qwen2.5")
    assert resp.content == "ok"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_llm_ollama.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/llm/providers/ollama.py`:
```python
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
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_llm_ollama.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/llm/providers/ollama.py tests/unit/test_llm_ollama.py
git commit -m "feat(llm): add OllamaProvider for local models"
```

---

## Task 8: LLMProviderFactory

**Files:**
- Create: `src/stockbacktest/llm/factory.py`
- Test: `tests/unit/test_llm_factory.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_llm_factory.py`:
```python
import pytest
from stockbacktest.llm.factory import LLMProviderFactory
from stockbacktest.llm.provider import LLMProvider
from stockbacktest.llm.providers.mock import MockLLMProvider


def test_factory_creates_mock():
    p = LLMProviderFactory.create("mock")
    assert isinstance(p, MockLLMProvider)
    assert isinstance(p, LLMProvider)


def test_factory_creates_mock_with_responses():
    p = LLMProviderFactory.create("mock", responses=[])
    assert isinstance(p, MockLLMProvider)


def test_factory_unknown_provider_raises():
    with pytest.raises(ValueError, match="Unknown provider"):
        LLMProviderFactory.create("nonexistent")


def test_factory_creates_openai_with_api_key(monkeypatch):
    # 避免真实 SDK 导入失败:monkeypatch _build_client
    from stockbacktest.llm.providers.openai import OpenAIProvider
    monkeypatch.setattr(OpenAIProvider, "_build_client", lambda self: None)
    p = LLMProviderFactory.create("openai", api_key="sk-test")
    assert p.__class__.__name__ == "OpenAIProvider"


def test_factory_creates_anthropic_with_api_key(monkeypatch):
    from stockbacktest.llm.providers.anthropic import AnthropicProvider
    monkeypatch.setattr(AnthropicProvider, "_build_client", lambda self: None)
    p = LLMProviderFactory.create("anthropic", api_key="sk-ant-test")
    assert p.__class__.__name__ == "AnthropicProvider"


def test_factory_creates_ollama(monkeypatch):
    from stockbacktest.llm.providers.ollama import OllamaProvider
    monkeypatch.setattr(OllamaProvider, "_build_client", lambda self: None)
    p = LLMProviderFactory.create("ollama", host="http://localhost:11434")
    assert p.__class__.__name__ == "OllamaProvider"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_llm_factory.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/llm/factory.py`:
```python
"""LLM provider 工厂:按名称实例化 provider。"""
from stockbacktest.llm.provider import LLMProvider
from stockbacktest.llm.providers.mock import MockLLMProvider


class LLMProviderFactory:
    """按 provider 名称创建实例。

    支持的 provider:
        - "mock": MockLLMProvider(测试用)
        - "openai": OpenAIProvider(需 llm-openai extras)
        - "anthropic": AnthropicProvider(需 llm-anthropic extras)
        - "ollama": OllamaProvider(需 llm-ollama extras)
    """

    @staticmethod
    def create(name: str, **kwargs) -> LLMProvider:
        name = name.lower()
        if name == "mock":
            return MockLLMProvider(**kwargs)
        if name == "openai":
            from stockbacktest.llm.providers.openai import OpenAIProvider
            return OpenAIProvider(**kwargs)
        if name == "anthropic":
            from stockbacktest.llm.providers.anthropic import AnthropicProvider
            return AnthropicProvider(**kwargs)
        if name == "ollama":
            from stockbacktest.llm.providers.ollama import OllamaProvider
            return OllamaProvider(**kwargs)
        raise ValueError(f"Unknown provider: {name}")
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_llm_factory.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/llm/factory.py tests/unit/test_llm_factory.py
git commit -m "feat(llm): add LLMProviderFactory"
```

---

## Task 9: BaseAgent 基类

**Files:**
- Create: `src/stockbacktest/agents/base.py`
- Test: `tests/unit/test_agent_base.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_agent_base.py`:
```python
import pytest
from pydantic import BaseModel
from stockbacktest.agents.base import BaseAgent
from stockbacktest.llm.provider import LLMProvider, Message, LLMResponse, TokenUsage
from stockbacktest.llm.providers.mock import MockLLMProvider


class _OutSchema(BaseModel):
    answer: str


class _EchoAgent(BaseAgent):
    """测试用 agent:把用户输入原样放进 answer。"""
    name = "echo"
    system_prompt = "You are an echo agent."

    def run(self, user_input: str) -> _OutSchema:
        return self._call(
            input_text=user_input,
            output_schema=_OutSchema,
        )


def test_base_agent_is_abstract():
    import inspect
    assert inspect.isabstract(BaseAgent)


def test_echo_agent_returns_structured_output():
    # mock 返回 JSON 字符串
    resp = LLMResponse(
        content='{"answer": "hello back"}',
        model="mock",
        usage=TokenUsage(prompt_tokens=5, completion_tokens=5),
    )
    mock = MockLLMProvider(responses=[resp])
    agent = _EchoAgent(provider=mock, model="mock")
    out = agent.run("hello")
    assert isinstance(out, _OutSchema)
    assert out.answer == "hello back"


def test_base_agent_records_last_response():
    resp = LLMResponse(
        content='{"answer": "x"}', model="mock",
        usage=TokenUsage(prompt_tokens=1, completion_tokens=1),
    )
    mock = MockLLMProvider(responses=[resp])
    agent = _EchoAgent(provider=mock, model="mock")
    agent.run("hi")
    assert agent.last_response is not None
    assert agent.last_response.content == '{"answer": "x"}'


def test_base_agent_sends_system_prompt():
    resp = LLMResponse(
        content='{"answer": "x"}', model="mock",
        usage=TokenUsage(prompt_tokens=1, completion_tokens=1),
    )
    mock = MockLLMProvider(responses=[resp])
    agent = _EchoAgent(provider=mock, model="mock")
    agent.run("hi")
    assert len(mock.calls) == 1
    msgs = mock.calls[0].messages
    assert msgs[0].role == "system"
    assert msgs[0].content == "You are an echo agent."
    assert msgs[1].role == "user"


def test_base_agent_raises_on_invalid_json():
    resp = LLMResponse(
        content="not json",
        model="mock",
        usage=TokenUsage(prompt_tokens=1, completion_tokens=1),
    )
    mock = MockLLMProvider(responses=[resp])
    agent = _EchoAgent(provider=mock, model="mock")
    with pytest.raises(ValueError, match="JSON"):
        agent.run("hi")


def test_base_agent_retries_on_invalid_json():
    bad = LLMResponse(content="oops", model="mock",
                      usage=TokenUsage(prompt_tokens=1, completion_tokens=1))
    good = LLMResponse(content='{"answer": "ok"}', model="mock",
                      usage=TokenUsage(prompt_tokens=1, completion_tokens=1))
    mock = MockLLMProvider(responses=[bad, good])
    agent = _EchoAgent(provider=mock, model="mock")
    out = agent.run("hi")
    assert out.answer == "ok"
    assert len(mock.calls) == 2
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_agent_base.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/agents/base.py`:
```python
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
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_agent_base.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/agents/base.py tests/unit/test_agent_base.py
git commit -m "feat(agents): add BaseAgent with structured output and retry"
```

---

## Task 10: ASTValidator(白名单校验)

**Files:**
- Create: `src/stockbacktest/sandbox/validator.py`
- Test: `tests/unit/test_sandbox_validator.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_sandbox_validator.py`:
```python
import pytest
from stockbacktest.sandbox.validator import ASTValidator, ValidationResult


VALID_STRATEGY = '''
import numpy as np
import pandas as pd
from stockbacktest import Strategy, BarContext, OrderIntent

class MyStrategy(Strategy):
    def on_bar(self, ctx: BarContext):
        return []
'''

EVIL_OS = '''
import os
os.system("rm -rf /")
'''

EVIL_SUBPROCESS = '''
import subprocess
subprocess.run(["ls"])
'''

EVIL_SOCKET = '''
import socket
s = socket.socket()
'''

EVIL_OPEN = '''
with open("/etc/passwd") as f:
    pass
'''

EVIL_EXEC = '''
exec("import os")
'''

EVIL_IMPORT_AS = '''
import numpy as evil_np
'''


def test_valid_strategy_passes():
    r = ASTValidator().validate(VALID_STRATEGY)
    assert r.passed
    assert r.errors == []


def test_os_import_rejected():
    r = ASTValidator().validate(EVIL_OS)
    assert not r.passed
    assert any("os" in e for e in r.errors)


def test_subprocess_rejected():
    r = ASTValidator().validate(EVIL_SUBPROCESS)
    assert not r.passed


def test_socket_rejected():
    r = ASTValidator().validate(EVIL_SOCKET)
    assert not r.passed


def test_open_call_rejected():
    r = ASTValidator().validate(EVIL_OPEN)
    assert not r.passed


def test_exec_rejected():
    r = ASTValidator().validate(EVIL_EXEC)
    assert not r.passed


def test_alias_import_allowed_for_whitelisted():
    """白名单模块可用别名(numpy as evil_np 仍允许)。"""
    r = ASTValidator().validate(EVIL_IMPORT_AS)
    assert r.passed


def test_syntax_error_reported():
    r = ASTValidator().validate("def broken(:")
    assert not r.passed
    assert any("syntax" in e.lower() for e in r.errors)


def test_missing_strategy_subclass_rejected():
    """策略代码必须继承 Strategy。"""
    no_subclass = '''
import numpy as np
class NotAStrategy:
    def on_bar(self, ctx):
        return []
'''
    r = ASTValidator().validate(no_subclass)
    assert not r.passed
    assert any("Strategy" in e for e in r.errors)


def test_validation_result_model():
    r = ValidationResult(passed=True, errors=[])
    assert r.passed
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_sandbox_validator.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/sandbox/validator.py`:
```python
"""AST 静态校验:检查策略代码导入白名单与危险调用。"""
import ast

from pydantic import BaseModel

# 允许导入的模块白名单
_ALLOWED_MODULES = {
    "numpy", "np",
    "pandas", "pd",
    "stockbacktest",
    "math",
    "statistics",
    "datetime",
    "typing",
    "dataclasses",
}

# 禁止的内置函数
_FORBIDDEN_BUILTINS = {"exec", "eval", "compile", "open", "__import__", "globals", "locals"}


class ValidationResult(BaseModel):
    """校验结果。"""
    passed: bool
    errors: list[str] = []


class ASTValidator:
    """静态分析策略代码,拒绝危险导入与调用。

    规则:
        1. 语法必须正确
        2. import 的模块必须在白名单
        3. 禁止调用 exec/eval/open 等危险内置
        4. 必须有至少一个类继承 Strategy
    """

    def validate(self, code: str) -> ValidationResult:
        errors: list[str] = []

        # 1. 语法检查
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return ValidationResult(passed=False, errors=[f"Syntax error: {e}"])

        # 2. 遍历 AST
        has_strategy_subclass = False
        for node in ast.walk(tree):
            # import 检查
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] not in _ALLOWED_MODULES:
                        errors.append(f"禁止导入模块: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.split(".")[0] not in _ALLOWED_MODULES:
                    errors.append(f"禁止导入模块: {node.module}")
            # 危险内置调用
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id in _FORBIDDEN_BUILTINS:
                    errors.append(f"禁止调用内置函数: {func.id}")
            # 类继承检查
            elif isinstance(node, ast.ClassDef):
                for base in node.bases:
                    if isinstance(base, ast.Name) and base.id == "Strategy":
                        has_strategy_subclass = True
                    elif isinstance(base, ast.Attribute) and base.attr == "Strategy":
                        has_strategy_subclass = True

        if not has_strategy_subclass:
            errors.append("策略代码必须包含一个继承 Strategy 的类")

        return ValidationResult(passed=len(errors) == 0, errors=errors)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_sandbox_validator.py -v`
Expected: 11 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/sandbox/validator.py tests/unit/test_sandbox_validator.py
git commit -m "feat(sandbox): add ASTValidator with import whitelist"
```

---

## Task 11: DryRunRunner

**Files:**
- Create: `src/stockbacktest/sandbox/runner.py`
- Test: `tests/unit/test_sandbox_runner.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_sandbox_runner.py`:
```python
from datetime import date
from pathlib import Path
import pytest
from stockbacktest.sandbox.runner import DryRunRunner, DryRunResult
from stockbacktest.models.config import BacktestConfig


VALID_CODE = '''
import numpy as np
from stockbacktest import Strategy, BarContext, OrderIntent

class MyStrategy(Strategy):
    def on_bar(self, ctx: BarContext):
        return []
'''

BAD_CODE_NO_STRATEGY = '''
class Foo:
    pass
'''

CODE_THAT_RAISES = '''
from stockbacktest import Strategy, BarContext, OrderIntent

class BadStrategy(Strategy):
    def on_bar(self, ctx: BarContext):
        raise ValueError("boom")
'''


@pytest.fixture
def data_dir(tmp_path, sample_bars_by_symbol):
    """提供 CSV 数据目录(测试用 fallback)。"""
    for sym, df in sample_bars_by_symbol.items():
        df.to_csv(tmp_path / f"{sym}.csv", index=False)
    return tmp_path


def test_dry_run_valid_code_succeeds(data_dir):
    runner = DryRunRunner(data_cache_dir=data_dir)
    result = runner.run(VALID_CODE, class_name="MyStrategy",
                        symbols=["000001.SZ"],
                        start=date(2024, 1, 2), end=date(2024, 1, 8))
    assert result.passed
    assert result.error is None


def test_dry_run_missing_strategy_class_fails(data_dir):
    runner = DryRunRunner(data_cache_dir=data_dir)
    result = runner.run(BAD_CODE_NO_STRATEGY, class_name="MyStrategy",
                        symbols=["000001.SZ"],
                        start=date(2024, 1, 2), end=date(2024, 1, 8))
    assert not result.passed
    assert "MyStrategy" in result.error or "class" in result.error.lower()


def test_dry_run_strategy_raises_captured(data_dir):
    """策略运行时抛异常应被捕获,标记为失败。"""
    runner = DryRunRunner(data_cache_dir=data_dir)
    result = runner.run(CODE_THAT_RAISES, class_name="BadStrategy",
                        symbols=["000001.SZ"],
                        start=date(2024, 1, 2), end=date(2024, 1, 8))
    assert not result.passed
    assert "boom" in result.error


def test_dry_run_result_model():
    r = DryRunResult(passed=True, error=None)
    assert r.passed
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_sandbox_runner.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/sandbox/runner.py`:
```python
"""DryRun 执行器:用 Backtester 跑小规模回测验证策略可执行。"""
import importlib.util
import sys
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from stockbacktest.engine.backtester import Backtester
from stockbacktest.engine.datafeed import DataFeed
from stockbacktest.engine.strategy import Strategy
from stockbacktest.models.config import BacktestConfig


class DryRunResult(BaseModel):
    """DryRun 执行结果。"""
    passed: bool
    error: str | None = None


class DryRunRunner:
    """执行策略代码,用小规模数据 DryRun。

    流程:
        1. 动态 import 代码字符串(独立模块命名空间)
        2. 取出指定 class_name 的 Strategy 子类
        3. 用 BacktestConfig + DataFeed(CSV fallback)跑短回测
        4. 捕获任何异常,返回结构化结果
    """

    def __init__(self, data_cache_dir: Path):
        self.data_cache_dir = Path(data_cache_dir)

    def run(self, code: str, class_name: str,
            symbols: list[str], start: date, end: date) -> DryRunResult:
        # 1. 动态加载代码
        mod_name = f"_sandbox_strategy_{abs(hash(code))}"
        try:
            spec = importlib.util.spec_from_loader(mod_name, loader=None)
            if spec is None:
                return DryRunResult(passed=False, error="无法创建模块 spec")
            mod = importlib.util.module_from_spec(spec)
            # 注入 stockbacktest 到模块命名空间(支持 from stockbacktest import ...)
            mod.__dict__["__name__"] = mod_name
            sys.modules[mod_name] = mod
            exec(compile(code, "<sandbox>", "exec"), mod.__dict__)
        except Exception as e:
            sys.modules.pop(mod_name, None)
            return DryRunResult(passed=False, error=f"代码加载失败: {e}")

        # 2. 取出策略类
        cls = mod.__dict__.get(class_name)
        if cls is None:
            sys.modules.pop(mod_name, None)
            return DryRunResult(
                passed=False,
                error=f"未找到策略类: {class_name}",
            )
        if not (isinstance(cls, type) and issubclass(cls, Strategy)):
            sys.modules.pop(mod_name, None)
            return DryRunResult(
                passed=False,
                error=f"{class_name} 不是 Strategy 的子类",
            )

        # 3. DryRun 回测
        try:
            cfg = BacktestConfig(
                universe=symbols,
                start_date=start,
                end_date=end,
                initial_capital=100_000.0,
            )
            datafeed = DataFeed(cache_dir=self.data_cache_dir, use_akshare=False)
            engine = Backtester(cfg, datafeed=datafeed)
            engine.run(cls())
        except Exception as e:
            return DryRunResult(passed=False, error=f"策略执行失败: {e}")
        finally:
            sys.modules.pop(mod_name, None)

        return DryRunResult(passed=True, error=None)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_sandbox_runner.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/sandbox/runner.py tests/unit/test_sandbox_runner.py
git commit -m "feat(sandbox): add DryRunRunner using Backtester"
```

---

## Task 12: 沙箱综合校验流水线

**Files:**
- Create: `src/stockbacktest/sandbox/__init__.py`(更新,导出校验器)
- Create: `src/stockbacktest/sandbox/pipeline.py`
- Test: `tests/integration/test_sandbox_pipeline.py`

- [ ] **Step 1: 写失败测试**

`tests/integration/test_sandbox_pipeline.py`:
```python
from datetime import date
import pytest
from stockbacktest.sandbox.pipeline import SandboxPipeline, SandboxResult


VALID_CODE = '''
import numpy as np
from stockbacktest import Strategy, BarContext, OrderIntent

class GoodStrategy(Strategy):
    def on_bar(self, ctx: BarContext):
        return []
'''

DANGEROUS_CODE = '''
import os
class BadStrategy(Strategy):
    def on_bar(self, ctx):
        return []
'''

RUNTIME_ERROR_CODE = '''
from stockbacktest import Strategy, BarContext
class CrashStrategy(Strategy):
    def on_bar(self, ctx: BarContext):
        raise RuntimeError("crash")
'''


@pytest.fixture
def data_dir(tmp_path, sample_bars_by_symbol):
    for sym, df in sample_bars_by_symbol.items():
        df.to_csv(tmp_path / f"{sym}.csv", index=False)
    return tmp_path


def test_pipeline_validates_and_runs_valid_code(data_dir):
    pipe = SandboxPipeline(data_cache_dir=data_dir)
    result = pipe.check(VALID_CODE, class_name="GoodStrategy",
                       symbols=["000001.SZ"],
                       start=date(2024, 1, 2), end=date(2024, 1, 8))
    assert result.passed
    assert result.ast_passed
    assert result.dryrun_passed


def test_pipeline_rejects_dangerous_code_without_dryrun(data_dir):
    """AST 失败时不应执行 DryRun(安全优先)。"""
    pipe = SandboxPipeline(data_cache_dir=data_dir)
    result = pipe.check(DANGEROUS_CODE, class_name="BadStrategy",
                       symbols=["000001.SZ"],
                       start=date(2024, 1, 2), end=date(2024, 1, 8))
    assert not result.passed
    assert not result.ast_passed
    assert result.dryrun_passed is None  # 未执行
    assert result.ast_errors  # 有错误信息


def test_pipeline_catches_runtime_error(data_dir):
    pipe = SandboxPipeline(data_cache_dir=data_dir)
    result = pipe.check(RUNTIME_ERROR_CODE, class_name="CrashStrategy",
                       symbols=["000001.SZ"],
                       start=date(2024, 1, 2), end=date(2024, 1, 8))
    assert not result.passed
    assert result.ast_passed
    assert not result.dryrun_passed
    assert "crash" in (result.dryrun_error or "")


def test_sandbox_result_model():
    r = SandboxResult(passed=True, ast_passed=True, dryrun_passed=True)
    assert r.passed
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/integration/test_sandbox_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

更新 `src/stockbacktest/sandbox/__init__.py`:
```python
"""沙箱:策略代码静态校验 + 动态 DryRun。"""
from stockbacktest.sandbox.pipeline import SandboxPipeline, SandboxResult
from stockbacktest.sandbox.runner import DryRunResult, DryRunRunner
from stockbacktest.sandbox.validator import ASTValidator, ValidationResult

__all__ = [
    "SandboxPipeline", "SandboxResult",
    "DryRunRunner", "DryRunResult",
    "ASTValidator", "ValidationResult",
]
```

`src/stockbacktest/sandbox/pipeline.py`:
```python
"""沙箱综合校验:先 AST 静态检查,通过后再 DryRun。"""
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from stockbacktest.sandbox.runner import DryRunResult, DryRunRunner
from stockbacktest.sandbox.validator import ASTValidator, ValidationResult


class SandboxResult(BaseModel):
    """综合校验结果。"""
    passed: bool
    ast_passed: bool
    ast_errors: list[str] = []
    dryrun_passed: bool | None = None    # None 表示未执行(AST 失败时跳过)
    dryrun_error: str | None = None


class SandboxPipeline:
    """AST 校验 → DryRun 两阶段。

    安全优先:AST 失败时不执行 DryRun(避免执行危险代码)。
    """

    def __init__(self, data_cache_dir: Path):
        self.validator = ASTValidator()
        self.runner = DryRunRunner(data_cache_dir=data_cache_dir)

    def check(self, code: str, class_name: str,
              symbols: list[str], start: date, end: date) -> SandboxResult:
        # 1. AST 静态校验
        ast_result: ValidationResult = self.validator.validate(code)
        if not ast_result.passed:
            return SandboxResult(
                passed=False,
                ast_passed=False,
                ast_errors=ast_result.errors,
                dryrun_passed=None,
            )

        # 2. DryRun 动态执行
        dry: DryRunResult = self.runner.run(
            code, class_name=class_name,
            symbols=symbols, start=start, end=end,
        )
        return SandboxResult(
            passed=dry.passed,
            ast_passed=True,
            ast_errors=[],
            dryrun_passed=dry.passed,
            dryrun_error=dry.error,
        )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/integration/test_sandbox_pipeline.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/sandbox/__init__.py src/stockbacktest/sandbox/pipeline.py tests/integration/test_sandbox_pipeline.py
git commit -m "feat(sandbox): add SandboxPipeline combining AST + DryRun"
```

---

## Task 13: API 导出与全量回归

**Files:**
- Modify: `src/stockbacktest/__init__.py`
- Test: 全量回归

- [ ] **Step 1: 更新 `__init__.py` 导出 LLM/sandbox API**

读取 `/workspace/src/stockbacktest/__init__.py`,在现有导出基础上追加 LLM 与沙箱的公开 API。最终内容应为:

```python
"""stockbacktest: stock backtesting with LLM agents."""
__version__ = "0.1.0"

# Engine & models (Plan 1)
from stockbacktest.engine.backtester import Backtester
from stockbacktest.engine.strategy import Strategy, BarContext, SessionContext
from stockbacktest.models.config import BacktestConfig
from stockbacktest.models.engine import Bar, OrderIntent, Fill, Position
from stockbacktest.models.result import BacktestResult, PerformanceMetrics, Trade, Holding
from stockbacktest.models.strategy import StrategySpec

# LLM (Plan 2)
from stockbacktest.llm.provider import (
    LLMProvider, Message, LLMResponse, TokenUsage, ToolCall,
)
from stockbacktest.llm.factory import LLMProviderFactory
from stockbacktest.llm.providers.mock import MockLLMProvider

# Agents (Plan 2)
from stockbacktest.agents.base import BaseAgent

# Sandbox (Plan 2)
from stockbacktest.sandbox import (
    SandboxPipeline, SandboxResult,
    DryRunRunner, DryRunResult,
    ASTValidator, ValidationResult,
)

__all__ = [
    # Plan 1
    "Backtester", "Strategy", "BarContext", "SessionContext",
    "BacktestConfig", "Bar", "OrderIntent", "Fill", "Position",
    "BacktestResult", "PerformanceMetrics", "Trade", "Holding",
    "StrategySpec",
    # Plan 2 - LLM
    "LLMProvider", "Message", "LLMResponse", "TokenUsage", "ToolCall",
    "LLMProviderFactory", "MockLLMProvider",
    # Plan 2 - Agents
    "BaseAgent",
    # Plan 2 - Sandbox
    "SandboxPipeline", "SandboxResult",
    "DryRunRunner", "DryRunResult",
    "ASTValidator", "ValidationResult",
]
```

- [ ] **Step 2: 运行全量测试**

Run: `pytest -v`
Expected: 所有测试通过(Plan 1 的 69 + Plan 2 新增约 60 = 约 129 个)。

- [ ] **Step 3: 运行 lint**

Run: `ruff check src tests`
Expected: 无错误。

- [ ] **Step 4: 验证 import 公开 API**

Run:
```bash
python -c "from stockbacktest import LLMProvider, MockLLMProvider, LLMProviderFactory, BaseAgent, SandboxPipeline, ASTValidator, DryRunRunner; print('OK')"
```
Expected: 输出 `OK`

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/__init__.py
git commit -m "feat: export LLM/agents/sandbox public API"
```

---

## 完成标准

本计划完成后,系统具备:

1. ✅ 多 provider LLM 抽象:`LLMProvider` 统一接口,OpenAI/Anthropic/Ollama 三个实现 + Mock(测试)
2. ✅ `LLMProviderFactory`:按名称实例化,SDK 延迟导入
3. ✅ `BaseAgent`:封装 prompt 渲染 + LLM 调用 + 结构化输出 + JSON 重试
4. ✅ 沙箱 `ASTValidator`:导入白名单(numpy/pandas/stockbacktest 等),禁危险内置(exec/eval/open),强制继承 Strategy
5. ✅ 沙箱 `DryRunRunner`:用 Backtester 跑小规模回测,捕获运行时异常
6. ✅ 沙箱 `SandboxPipeline`:AST → DryRun 两阶段,AST 失败不执行 DryRun
7. ✅ 全量测试覆盖,无网络依赖(真实 LLM 用 mock SDK)

**用户可立即**:用 `SandboxPipeline.check(code, class_name, ...)` 校验策略代码;用 `MockLLMProvider` 测试 agent 调用。

**后续计划**:
- Plan 3: 基于 BaseAgent 实现 4 个 agents(Planner/Coder/Analyst/Reporter)
- Plan 4: 编排器 + 持久化 + 重放
- Plan 5: CLI + 报告 + 配置

---

## 自审笔记

**Spec coverage(对照设计第 4 节)**:
- LLM 抽象层(LLMProvider、3 provider、Factory)→ Task 3-8 全覆盖
- Agent 基类(BaseAgent + _call)→ Task 9 覆盖
- 沙箱 AST 检查 + 白名单 → Task 10 ASTValidator
- 沙箱 DryRun(1 标的 × 10 日)→ Task 11 DryRunRunner(用 Backtester,数据来自 sample_bars fixture)
- 沙箱校验闭环(AST 失败不执行 DryRun)→ Task 12 SandboxPipeline
- temperature=0.2 默认 → Task 3 LLMProvider.complete 签名默认值
- 失败重试 3 次(指数退避)→ Task 5/6/7 provider 实现的 max_retries=3
- 记录 token 用量 → Task 2 TokenUsage 模型 + Task 4 mock 记录 calls
- 结构化输出(provider 支持则用,否则 JSON mode + 校验)→ Task 9 BaseAgent._call 用 json.loads + pydantic 校验
- 白名单: numpy/pandas/stockbacktest → Task 10 _ALLOWED_MODULES
- 禁 import os/subprocess/socket → Task 10 测试覆盖
- Coder 自检闭环(错误回灌 LLM)→ Plan 3 的 Coder agent(本计划提供沙箱基础)

**Placeholder scan**:无 TODO/TBD,所有步骤含完整代码。

**Type consistency**:
- `LLMProvider.complete` 签名在 Task 3 定义(messages, model, temperature, response_format, tools, max_tokens),Task 4/5/6/7/9 实现一致
- `LLMResponse` 字段(content, model, usage, tool_calls, raw)在 Task 2 定义,各 provider 解析一致
- `MockLLMProvider(responses=[...])` 接口在 Task 4 定义,Task 8/9 测试使用一致
- `BaseAgent._call(input_text, output_schema, temperature)` 在 Task 9 定义,Task 9 测试使用一致
- `ASTValidator.validate(code)` → `ValidationResult` 在 Task 10 定义,Task 12 调用一致
- `DryRunRunner.run(code, class_name, symbols, start, end)` → `DryRunResult` 在 Task 11 定义,Task 12 调用一致
- `SandboxPipeline.check(code, class_name, symbols, start, end)` → `SandboxResult` 在 Task 12 定义

**Ambiguity check**:
- Task 5 OpenAI `_build_client` 在 SDK 缺失时的行为:Step 4 已明确——延迟到 complete 时报错,测试通过替换 `_client` 绕过
- Task 11 DryRunRunner 的 `mod.__dict__` 注入:`from stockbacktest import ...` 在策略代码中依赖已安装的 stockbacktest 包(本项目本身),无需额外注入
- Task 12 SandboxPipeline 的 dryrun_passed=None 语义:AST 失败时 DryRun 未执行,用 None 区分「未执行」与「执行失败」
