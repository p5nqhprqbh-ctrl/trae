"""回测配置数据契约。"""
from datetime import date

from pydantic import BaseModel, field_validator, model_validator


class BacktestConfig(BaseModel):
    """单次回测的确定性配置。"""
    universe: list[str]
    start_date: date
    end_date: date
    initial_capital: float = 1_000_000.0
    commission_rate: float = 0.0003      # 双向佣金费率
    stamp_tax_rate: float = 0.001        # 印花税(仅卖出)
    slippage_bps: float = 5.0            # 滑点(bps)
    benchmark: str = "000300.SH"
    out_of_sample_start: date | None = None  # 样本外起始日(过拟合防护)

    @field_validator("universe")
    @classmethod
    def _universe_nonempty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("universe 不能为空")
        return v

    @field_validator("initial_capital")
    @classmethod
    def _capital_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("initial_capital 必须为正")
        return v

    @model_validator(mode="after")
    def _check_dates(self) -> "BacktestConfig":
        if self.end_date < self.start_date:
            raise ValueError("end_date 不能早于 start_date")
        return self
