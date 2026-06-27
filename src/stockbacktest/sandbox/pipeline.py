"""沙箱综合校验:先 AST 静态检查,通过后再 DryRun。"""
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from stockbacktest.sandbox.runner import DryRunResult, DryRunRunner
from stockbacktest.sandbox.validator import ASTValidator, ValidationResult


class SandboxResult(BaseModel):
    """综合校验结果。"""
    passed: bool
    ast_passed: bool
    ast_errors: list[str] = []
    dryrun_passed: bool | None = None    # None 表示未执行(AST 失败时跳过)
    dryrun_error: str | None = None


class SandboxPipeline:
    """AST 校验 → DryRun 两阶段。

    安全优先:AST 失败时不执行 DryRun(避免执行危险代码)。
    """

    def __init__(self, data_cache_dir: Path):
        self.validator = ASTValidator()
        self.runner = DryRunRunner(data_cache_dir=data_cache_dir)

    def check(self, code: str, class_name: str,
              symbols: list[str], start: date, end: date) -> SandboxResult:
        # 1. AST 静态校验
        ast_result: ValidationResult = self.validator.validate(code)
        if not ast_result.passed:
            return SandboxResult(
                passed=False,
                ast_passed=False,
                ast_errors=ast_result.errors,
                dryrun_passed=None,
            )

        # 2. DryRun 动态执行
        dry: DryRunResult = self.runner.run(
            code, class_name=class_name,
            symbols=symbols, start=start, end=end,
        )
        return SandboxResult(
            passed=dry.passed,
            ast_passed=True,
            ast_errors=[],
            dryrun_passed=dry.passed,
            dryrun_error=dry.error,
        )
