"""回测结果数据契约。"""
from datetime import date, datetime
from typing import Literal

import pandas as pd
from pydantic import BaseModel, field_validator


class PerformanceMetrics(BaseModel):
    """确定性计算的绩效指标。LLM 不可修改。"""
    total_return: float
    annual_return: float
    sharpe_ratio: float
    max_drawdown: float                  # 负值
    win_rate: float                      # 0-1
    profit_factor: float
    turnover: float
    benchmark_return: float
    alpha: float
    beta: float


class Trade(BaseModel):
    """成交记录(用于报告与指标计算)。"""
    symbol: str
    direction: Literal["buy", "sell"]
    quantity: int
    price: float
    commission: float
    stamp_tax: float
    timestamp: datetime


class Holding(BaseModel):
    """每日持仓快照。"""
    date: date
    cash: float
    positions: dict[str, tuple[int, float]]  # symbol -> (quantity, avg_cost)


class BacktestResult(BaseModel):
    """回测引擎最终产出。"""
    trades: list[Trade]
    equity_curve: pd.DataFrame            # columns: date, equity, (benchmark)
    holdings: list[Holding]
    metrics: PerformanceMetrics
    in_sample: bool
    iteration: int

    # 允许 pandas 类型
    model_config = {"arbitrary_types_allowed": True}

    @field_validator("iteration")
    @classmethod
    def _iter_positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError("iteration 必须 >= 1")
        return v
