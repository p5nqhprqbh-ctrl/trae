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
