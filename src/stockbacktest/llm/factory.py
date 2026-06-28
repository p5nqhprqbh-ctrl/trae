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
