"""引擎内部数据模型:Bar / OrderIntent / Fill / Position。"""
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, field_validator, model_validator


class Bar(BaseModel):
    """单根 OHLCV K 线。"""
    symbol: str
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: float

    @field_validator("open", "high", "low", "close")
    @classmethod
    def _price_nonneg(cls, v: float) -> float:
        if v < 0:
            raise ValueError("价格不能为负")
        return v


class OrderIntent(BaseModel):
    """策略产生的交易意图。"""
    symbol: str
    direction: Literal["buy", "sell"]
    quantity: int | None = None
    target_pct: float | None = None       # 0-1,目标仓位占总市值比例
    order_type: Literal["market", "limit"] = "market"
    limit_price: float | None = None

    @model_validator(mode="after")
    def _require_qty_or_pct(self) -> "OrderIntent":
        if self.quantity is None and self.target_pct is None:
            raise ValueError("quantity 与 target_pct 必须指定其一")
        return self

    @field_validator("quantity")
    @classmethod
    def _qty_positive(cls, v: int | None) -> int | None:
        if v is not None and v <= 0:
            raise ValueError("quantity 必须为正")
        return v

    @field_validator("target_pct")
    @classmethod
    def _pct_range(cls, v: float | None) -> float | None:
        if v is not None and not (0 <= v <= 1):
            raise ValueError("target_pct 必须在 [0, 1]")
        return v


class Fill(BaseModel):
    """已成交记录。"""
    symbol: str
    direction: Literal["buy", "sell"]
    quantity: int
    price: float
    commission: float
    stamp_tax: float
    timestamp: datetime

    @field_validator("quantity")
    @classmethod
    def _qty_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("quantity 必须为正")
        return v


class Position(BaseModel):
    """单个标的的持仓快照。"""
    symbol: str
    quantity: int
    avg_cost: float
    last_price: float

    def market_value(self) -> float:
        """持仓市值。"""
        return self.quantity * self.last_price
