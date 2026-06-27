"""策略基类与执行上下文。用户继承 Strategy 实现 on_bar。"""
from abc import ABC, abstractmethod
from datetime import date

import pandas as pd

from stockbacktest.models.engine import Bar, OrderIntent


class SessionContext:
    """回测会话上下文(会话开始/结束传入)。"""
    def __init__(self, universe: list[str], start_date: date, end_date: date):
        self.universe = universe
        self.start_date = start_date
        self.end_date = end_date


class BarContext:
    """每个 bar 的上下文(传入 on_bar)。"""
    def __init__(self, date: date, bar: Bar, history: pd.DataFrame,
                 portfolio, universe: list[str]):
        self.date = date
        self.bar = bar
        self.history = history           # 截至当前 bar 的历史行情(含当前)
        self.portfolio = portfolio       # 只读 PortfolioView(可为 None 于测试)
        self.universe = universe


class Strategy(ABC):
    """用户策略基类。Coder 产出的代码必须继承此类。"""

    def on_session_start(self, ctx: SessionContext) -> None:
        """回测开始前调用,可做初始化。默认空实现。"""

    @abstractmethod
    def on_bar(self, ctx: BarContext) -> list[OrderIntent]:
        """每个 bar 调用,返回交易意图列表。"""

    def on_session_end(self, ctx: SessionContext) -> None:
        """回测结束后调用。默认空实现。"""
