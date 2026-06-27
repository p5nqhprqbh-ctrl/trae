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
