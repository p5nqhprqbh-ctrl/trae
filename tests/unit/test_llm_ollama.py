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
