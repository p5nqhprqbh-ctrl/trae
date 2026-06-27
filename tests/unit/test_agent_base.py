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
    # 默认 max_json_retries=2 → 共 3 次尝试;提供 3 个 bad 响应让重试周期走完
    mock = MockLLMProvider(responses=[resp, resp, resp])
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
