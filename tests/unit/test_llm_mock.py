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
