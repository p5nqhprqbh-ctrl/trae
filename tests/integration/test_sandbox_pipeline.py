from datetime import date
import pytest
from stockbacktest.sandbox.pipeline import SandboxPipeline, SandboxResult


VALID_CODE = '''
import numpy as np
from stockbacktest import Strategy, BarContext, OrderIntent

class GoodStrategy(Strategy):
    def on_bar(self, ctx: BarContext):
        return []
'''

DANGEROUS_CODE = '''
import os
class BadStrategy(Strategy):
    def on_bar(self, ctx):
        return []
'''

RUNTIME_ERROR_CODE = '''
from stockbacktest import Strategy, BarContext
class CrashStrategy(Strategy):
    def on_bar(self, ctx: BarContext):
        raise RuntimeError("crash")
'''


@pytest.fixture
def data_dir(tmp_path, sample_bars_by_symbol):
    for sym, df in sample_bars_by_symbol.items():
        df.to_csv(tmp_path / f"{sym}.csv", index=False)
    return tmp_path


def test_pipeline_validates_and_runs_valid_code(data_dir):
    pipe = SandboxPipeline(data_cache_dir=data_dir)
    result = pipe.check(VALID_CODE, class_name="GoodStrategy",
                       symbols=["000001.SZ"],
                       start=date(2024, 1, 2), end=date(2024, 1, 8))
    assert result.passed
    assert result.ast_passed
    assert result.dryrun_passed


def test_pipeline_rejects_dangerous_code_without_dryrun(data_dir):
    """AST 失败时不应执行 DryRun(安全优先)。"""
    pipe = SandboxPipeline(data_cache_dir=data_dir)
    result = pipe.check(DANGEROUS_CODE, class_name="BadStrategy",
                       symbols=["000001.SZ"],
                       start=date(2024, 1, 2), end=date(2024, 1, 8))
    assert not result.passed
    assert not result.ast_passed
    assert result.dryrun_passed is None  # 未执行
    assert result.ast_errors  # 有错误信息


def test_pipeline_catches_runtime_error(data_dir):
    pipe = SandboxPipeline(data_cache_dir=data_dir)
    result = pipe.check(RUNTIME_ERROR_CODE, class_name="CrashStrategy",
                       symbols=["000001.SZ"],
                       start=date(2024, 1, 2), end=date(2024, 1, 8))
    assert not result.passed
    assert result.ast_passed
    assert not result.dryrun_passed
    assert "crash" in (result.dryrun_error or "")


def test_sandbox_result_model():
    r = SandboxResult(passed=True, ast_passed=True, dryrun_passed=True)
    assert r.passed
