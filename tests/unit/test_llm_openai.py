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
