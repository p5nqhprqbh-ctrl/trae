"""策略代码数据契约:Coder 产出。"""
from typing import Literal

from pydantic import BaseModel


class StrategyCode(BaseModel):
    """Coder 产出的可执行策略代码。"""
    code: str
    class_name: str
    dependencies: list[str] = []
    validation_status: Literal["pending", "passed", "failed"]
    validation_errors: list[str] = []
