"""DryRun 执行器:用 Backtester 跑小规模回测验证策略可执行。"""
import importlib.util
import sys
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from stockbacktest.engine.backtester import Backtester
from stockbacktest.engine.datafeed import DataFeed
from stockbacktest.engine.strategy import Strategy
from stockbacktest.models.config import BacktestConfig


class DryRunResult(BaseModel):
    """DryRun 执行结果。"""
    passed: bool
    error: str | None = None


class DryRunRunner:
    """执行策略代码,用小规模数据 DryRun。

    流程:
        1. 动态 import 代码字符串(独立模块命名空间)
        2. 取出指定 class_name 的 Strategy 子类
        3. 用 BacktestConfig + DataFeed(CSV fallback)跑短回测
        4. 捕获任何异常,返回结构化结果
    """

    def __init__(self, data_cache_dir: Path):
        self.data_cache_dir = Path(data_cache_dir)

    def run(self, code: str, class_name: str,
            symbols: list[str], start: date, end: date) -> DryRunResult:
        # 1. 动态加载代码
        mod_name = f"_sandbox_strategy_{abs(hash(code))}"
        try:
            spec = importlib.util.spec_from_loader(mod_name, loader=None)
            if spec is None:
                return DryRunResult(passed=False, error="无法创建模块 spec")
            mod = importlib.util.module_from_spec(spec)
            # 注入 stockbacktest 到模块命名空间(支持 from stockbacktest import ...)
            mod.__dict__["__name__"] = mod_name
            sys.modules[mod_name] = mod
            exec(compile(code, "<sandbox>", "exec"), mod.__dict__)
        except Exception as e:
            sys.modules.pop(mod_name, None)
            return DryRunResult(passed=False, error=f"代码加载失败: {e}")

        # 2. 取出策略类
        cls = mod.__dict__.get(class_name)
        if cls is None:
            sys.modules.pop(mod_name, None)
            return DryRunResult(
                passed=False,
                error=f"未找到策略类: {class_name}",
            )
        if not (isinstance(cls, type) and issubclass(cls, Strategy)):
            sys.modules.pop(mod_name, None)
            return DryRunResult(
                passed=False,
                error=f"{class_name} 不是 Strategy 的子类",
            )

        # 3. DryRun 回测
        try:
            cfg = BacktestConfig(
                universe=symbols,
                start_date=start,
                end_date=end,
                initial_capital=100_000.0,
            )
            datafeed = DataFeed(cache_dir=self.data_cache_dir, use_akshare=False)
            engine = Backtester(cfg, datafeed=datafeed)
            engine.run(cls())
        except Exception as e:
            return DryRunResult(passed=False, error=f"策略执行失败: {e}")
        finally:
            sys.modules.pop(mod_name, None)

        return DryRunResult(passed=True, error=None)
