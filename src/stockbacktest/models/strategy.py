"""策略规格数据契约:Planner 产出的结构化策略描述。"""
from typing import Literal

from pydantic import BaseModel, field_validator, model_validator


class UniverseRule(BaseModel):
    """标的范围规则。"""
    type: Literal["index_constituent", "explicit"]
    index: str | None = None               # type=index_constituent 时使用
    symbols: list[str] | None = None       # type=explicit 时使用

    @model_validator(mode="after")
    def _check_consistency(self) -> "UniverseRule":
        if self.type == "index_constituent" and not self.index:
            raise ValueError("index_constituent 类型必须提供 index")
        if self.type == "explicit" and not self.symbols:
            raise ValueError("explicit 类型必须提供 symbols")
        return self


class Signal(BaseModel):
    """交易信号定义(参数化)。"""
    name: str
    params: dict = {}


class PositionSizing(BaseModel):
    """仓位规则。"""
    type: Literal["equal_weight", "market_cap_weighted", "fixed_pct"]
    max_positions: int = 10

    @field_validator("max_positions")
    @classmethod
    def _positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("max_positions 必须为正")
        return v


class RiskControl(BaseModel):
    """风控规则。"""
    type: Literal["stop_loss", "take_profit", "max_position_pct"]
    pct: float                              # 0-1

    @field_validator("pct")
    @classmethod
    def _range(cls, v: float) -> float:
        if not (0 <= v <= 1):
            raise ValueError("pct 必须在 [0, 1]")
        return v


class StrategySpec(BaseModel):
    """策略完整规格。Planner 产出,Coder 据此生成代码。"""
    universe_rule: UniverseRule
    entry_signals: list[Signal]
    exit_signals: list[Signal]
    position_sizing: PositionSizing
    risk_controls: list[RiskControl] = []
    rebalance_freq: Literal["daily", "weekly", "monthly"] = "daily"
    assumptions: list[str] = []
