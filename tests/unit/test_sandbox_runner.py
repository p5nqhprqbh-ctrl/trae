from datetime import date
import pytest
from stockbacktest.sandbox.runner import DryRunRunner, DryRunResult


VALID_CODE = '''
import numpy as np
from stockbacktest import Strategy, BarContext, OrderIntent

class MyStrategy(Strategy):
    def on_bar(self, ctx: BarContext):
        return []
'''

BAD_CODE_NO_STRATEGY = '''
class Foo:
    pass
'''

CODE_THAT_RAISES = '''
from stockbacktest import Strategy, BarContext, OrderIntent

class BadStrategy(Strategy):
    def on_bar(self, ctx: BarContext):
        raise ValueError("boom")
'''


@pytest.fixture
def data_dir(tmp_path, sample_bars_by_symbol):
    """提供 CSV 数据目录(测试用 fallback)。"""
    for sym, df in sample_bars_by_symbol.items():
        df.to_csv(tmp_path / f"{sym}.csv", index=False)
    return tmp_path


def test_dry_run_valid_code_succeeds(data_dir):
    runner = DryRunRunner(data_cache_dir=data_dir)
    result = runner.run(VALID_CODE, class_name="MyStrategy",
                        symbols=["000001.SZ"],
                        start=date(2024, 1, 2), end=date(2024, 1, 8))
    assert result.passed
    assert result.error is None


def test_dry_run_missing_strategy_class_fails(data_dir):
    runner = DryRunRunner(data_cache_dir=data_dir)
    result = runner.run(BAD_CODE_NO_STRATEGY, class_name="MyStrategy",
                        symbols=["000001.SZ"],
                        start=date(2024, 1, 2), end=date(2024, 1, 8))
    assert not result.passed
    assert "MyStrategy" in result.error or "class" in result.error.lower()


def test_dry_run_strategy_raises_captured(data_dir):
    """策略运行时抛异常应被捕获,标记为失败。"""
    runner = DryRunRunner(data_cache_dir=data_dir)
    result = runner.run(CODE_THAT_RAISES, class_name="BadStrategy",
                        symbols=["000001.SZ"],
                        start=date(2024, 1, 2), end=date(2024, 1, 8))
    assert not result.passed
    assert "boom" in result.error


def test_dry_run_result_model():
    r = DryRunResult(passed=True, error=None)
    assert r.passed
