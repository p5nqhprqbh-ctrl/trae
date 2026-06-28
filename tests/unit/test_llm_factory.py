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
