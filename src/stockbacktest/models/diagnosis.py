"""策略诊断数据契约:Analyst 产出。"""
from typing import Literal

from pydantic import BaseModel, field_validator


class Issue(BaseModel):
    """策略缺陷。"""
    type: Literal["risk", "signal", "execution", "overfitting", "cost", "other"]
    description: str
    evidence: str = ""


class Diagnosis(BaseModel):
    """Analyst 对回测结果的诊断。"""
    metrics_summary: str
    identified_issues: list[Issue] = []
    suggested_changes: list[str] = []
    meets_criteria: bool
    overfitting_risk: float                  # 0-1
    next_action: Literal["iterate", "accept", "abort"]

    @field_validator("overfitting_risk")
    @classmethod
    def _risk_range(cls, v: float) -> float:
        if not (0 <= v <= 1):
            raise ValueError("overfitting_risk 必须在 [0, 1]")
        return v
