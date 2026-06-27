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
