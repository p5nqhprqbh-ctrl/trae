"""stockbacktest: stock backtesting with LLM agents."""
__version__ = "0.1.0"

from stockbacktest.engine.backtester import Backtester
from stockbacktest.engine.strategy import Strategy, BarContext, SessionContext
from stockbacktest.models.config import BacktestConfig
from stockbacktest.models.engine import Bar, OrderIntent, Fill, Position
from stockbacktest.models.result import BacktestResult, PerformanceMetrics, Trade, Holding
from stockbacktest.models.strategy import StrategySpec

__all__ = [
    "Backtester", "Strategy", "BarContext", "SessionContext",
    "BacktestConfig", "Bar", "OrderIntent", "Fill", "Position",
    "BacktestResult", "PerformanceMetrics", "Trade", "Holding",
    "StrategySpec",
]
