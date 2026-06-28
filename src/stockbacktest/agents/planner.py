"""Planner agent: 自然语言策略描述 → StrategySpec。"""
from stockbacktest.agents.base import BaseAgent
from stockbacktest.models.strategy import StrategySpec
from stockbacktest.prompts import load_prompt


class Planner(BaseAgent):
    """把用户自然语言策略描述翻译成结构化 StrategySpec。"""

    name = "planner"
    system_prompt = load_prompt("planner_v1")

    def run(self, strategy_text: str) -> StrategySpec:
        """返回解析后的 StrategySpec。"""
        result = self._call(
            input_text=strategy_text,
            output_schema=StrategySpec,
        )
        return result  # type: ignore[return-value]
