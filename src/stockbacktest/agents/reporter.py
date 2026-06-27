"""Reporter agent: 汇总 BacktestResult + Diagnosis + 迭代历史 → Markdown 报告。"""
import json

from stockbacktest.agents.base import BaseAgent
from stockbacktest.models.diagnosis import Diagnosis
from stockbacktest.models.result import BacktestResult
from stockbacktest.models.strategy import StrategySpec
from stockbacktest.prompts import load_prompt


class Reporter(BaseAgent):
    """生成人类可读的 Markdown 回测报告。"""

    name = "reporter"
    system_prompt = load_prompt("reporter_v1")

    def run(self, result: BacktestResult, diagnosis: Diagnosis,
            spec: StrategySpec,
            iteration_history: list[dict]) -> str:
        """返回 Markdown 报告字符串。"""
        input_text = self._render_input(result, diagnosis, spec, iteration_history)
        # Reporter 返回纯文本(Markdown),不用结构化输出
        report = self._call(input_text=input_text, output_schema=None)
        return report  # type: ignore[return-value]

    def _render_input(self, result: BacktestResult, diagnosis: Diagnosis,
                     spec: StrategySpec,
                     iteration_history: list[dict]) -> str:
        parts = [
            f"StrategySpec:\n{spec.model_dump_json(indent=2)}",
            f"\nFinal BacktestResult metrics:\n{result.metrics.model_dump_json(indent=2)}",
            f"\nDiagnosis:\n{diagnosis.model_dump_json(indent=2)}",
            f"\nIteration history:\n{json.dumps(iteration_history, indent=2, default=str)}",
        ]
        return "\n".join(parts)
