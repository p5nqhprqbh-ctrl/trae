"""Strategy Coder agent: StrategySpec → 可执行 StrategyCode(沙箱自检闭环)。"""
import json
from datetime import date
from pathlib import Path

from stockbacktest.agents.base import BaseAgent
from stockbacktest.models.diagnosis import Diagnosis
from stockbacktest.models.strategy import StrategySpec
from stockbacktest.models.strategy_code import StrategyCode
from stockbacktest.prompts import load_prompt
from stockbacktest.sandbox import SandboxPipeline


class Coder(BaseAgent):
    """把 StrategySpec 翻译成 Python 策略类。

    自检闭环:生成代码 → 沙箱校验(AST+DryRun)→ 失败把错误回灌 LLM 重写。
    """

    name = "coder"
    system_prompt = load_prompt("coder_v1")

    def __init__(self, provider, model: str, data_cache_dir: Path,
                 max_sandbox_retries: int = 2):
        super().__init__(provider=provider, model=model)
        self.sandbox = SandboxPipeline(data_cache_dir=data_cache_dir)
        self.max_sandbox_retries = max_sandbox_retries

    def run(self, spec: StrategySpec, symbols: list[str],
            start: date, end: date,
            prev_diagnosis: Diagnosis | None = None) -> StrategyCode:
        """生成并通过沙箱校验的策略代码。"""
        input_text = self._render_input(spec, prev_diagnosis)

        last_code: StrategyCode | None = None
        last_errors: list[str] = []
        for attempt in range(self.max_sandbox_retries + 1):
            # 1. 调 LLM 生成代码
            result = self._call(input_text=input_text, output_schema=StrategyCode)
            code: StrategyCode = result  # type: ignore[assignment]

            # 2. 沙箱校验
            sb_result = self.sandbox.check(
                code=code.code, class_name=code.class_name,
                symbols=symbols, start=start, end=end,
            )
            if sb_result.passed:
                return code.model_copy(update={
                    "validation_status": "passed",
                    "validation_errors": [],
                })

            # 3. 失败 → 把错误反馈给 LLM 重写
            last_code = code
            last_errors = []
            if not sb_result.ast_passed:
                last_errors.extend(sb_result.ast_errors)
            if sb_result.dryrun_error:
                last_errors.append(f"DryRun: {sb_result.dryrun_error}")
            input_text = self._render_input(spec, prev_diagnosis, last_errors)

        # 重试耗尽,返回 failed
        return last_code.model_copy(update={
            "validation_status": "failed",
            "validation_errors": last_errors,
        }) if last_code else StrategyCode(
            code="", class_name="", dependencies=[],
            validation_status="failed",
            validation_errors=["No code generated"],
        )

    def _render_input(self, spec: StrategySpec,
                      prev_diagnosis: Diagnosis | None = None,
                      errors: list[str] | None = None) -> str:
        parts = [f"StrategySpec:\n{spec.model_dump_json(indent=2)}"]
        if prev_diagnosis is not None:
            parts.append(f"\nPrevious diagnosis (apply suggested changes):\n"
                         f"{prev_diagnosis.model_dump_json(indent=2)}")
        if errors:
            parts.append(f"\nPrevious attempt failed with errors:\n" +
                         "\n".join(f"- {e}" for e in errors) +
                         "\nPlease fix and regenerate.")
        return "\n".join(parts)
