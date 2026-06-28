"""Analyst agent: BacktestResult → Diagnosis(指标解读+缺陷+改进建议)。"""
from stockbacktest.agents.base import BaseAgent
from stockbacktest.models.diagnosis import Diagnosis
from stockbacktest.models.result import BacktestResult
from stockbacktest.models.strategy import StrategySpec
from stockbacktest.prompts import load_prompt


class Analyst(BaseAgent):
    """解读绩效指标,定位缺陷,给出可执行改进建议。"""

    name = "analyst"
    system_prompt = load_prompt("analyst_v1")

    def run(self, result: BacktestResult, spec: StrategySpec,
            out_of_sample_result: BacktestResult | None = None) -> Diagnosis:
        """返回 Diagnosis。若提供样本外结果,一并比较。"""
        input_text = self._render_input(result, spec, out_of_sample_result)
        d = self._call(input_text=input_text, output_schema=Diagnosis)
        return d  # type: ignore[return-value]

    def _render_input(self, result: BacktestResult, spec: StrategySpec,
                      out_of_sample: BacktestResult | None) -> str:
        parts = [
            f"StrategySpec:\n{spec.model_dump_json(indent=2)}",
            f"\nIn-sample BacktestResult metrics:\n{result.metrics.model_dump_json(indent=2)}",
        ]
        if out_of_sample is not None:
            parts.append(
                f"\nOut-of-sample BacktestResult metrics:\n"
                f"{out_of_sample.metrics.model_dump_json(indent=2)}"
            )
        return "\n".join(parts)
