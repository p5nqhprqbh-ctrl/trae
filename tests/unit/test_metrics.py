from datetime import date
import numpy as np
import pandas as pd
import pytest
from stockbacktest.engine.metrics import MetricsCalc
from stockbacktest.models.engine import Fill
from stockbacktest.models.result import PerformanceMetrics, Trade


def _equity_series(returns: list[float], start=1_000_000.0):
    """从日收益率序列构造净值 DataFrame。"""
    eq = [start]
    for r in returns:
        eq.append(eq[-1] * (1 + r))
    dates = pd.date_range("2024-01-02", periods=len(eq))
    return pd.DataFrame({"date": dates, "equity": eq})


def test_total_return():
    eq = _equity_series([0.10])  # +10%
    m = MetricsCalc().compute(eq, trades=[], benchmark_returns=pd.Series([0.0]))
    assert m.total_return == pytest.approx(0.10, abs=1e-6)


def test_annual_return_scaling():
    # 252 个交易日,每日 +0.01% → 年化约 (1.001^252 - 1)
    daily = [0.001] * 252
    eq = _equity_series(daily)
    m = MetricsCalc().compute(eq, trades=[], benchmark_returns=pd.Series(daily))
    expected = (1.001 ** 252) - 1
    assert m.annual_return == pytest.approx(expected, abs=1e-4)


def test_max_drawdown():
    # 涨到 1.1M 再跌到 0.99M → 回撤约 -10%
    eq = _equity_series([0.10, -0.10])
    m = MetricsCalc().compute(eq, trades=[], benchmark_returns=pd.Series([0.0, 0.0]))
    # peak=1.1M, trough=0.99M → dd = 0.99/1.1 - 1 = -0.1
    assert m.max_drawdown == pytest.approx(-0.10, abs=1e-3)


def test_sharpe_ratio_zero_vol_returns_zero():
    eq = _equity_series([0.0] * 10)
    m = MetricsCalc().compute(eq, trades=[], benchmark_returns=pd.Series([0.0]*10))
    assert m.sharpe_ratio == 0.0


def test_win_rate_and_profit_factor():
    # 3 笔交易:盈 +100, 盈 +50, 亏 -30
    trades = [
        Trade(symbol="A", direction="sell", quantity=10, price=11, commission=0,
              stamp_tax=0, timestamp=pd.Timestamp("2024-01-03 09:30")),
        Trade(symbol="B", direction="sell", quantity=10, price=15, commission=0,
              stamp_tax=0, timestamp=pd.Timestamp("2024-01-04 09:30")),
        Trade(symbol="C", direction="sell", quantity=10, price=7, commission=0,
              stamp_tax=0, timestamp=pd.Timestamp("2024-01-05 09:30")),
    ]
    # 配对盈亏需持仓成本;本期简化:用 trades 的"卖出金额 - 假设成本"作 PnL
    # 实现中以 fill 配对计算。测试用直接构造:
    eq = _equity_series([0.0])
    m = MetricsCalc().compute(eq, trades=trades, benchmark_returns=pd.Series([0.0]),
                              trade_pnls=[100.0, 50.0, -30.0])
    assert m.win_rate == pytest.approx(2/3)
    assert m.profit_factor == pytest.approx(150.0 / 30.0)


def test_alpha_beta_regression():
    # 构造策略收益 = 0.5 * 基准收益 + 0.02(常数 alpha)
    rng = np.random.default_rng(42)
    bench = rng.normal(0.001, 0.01, 100)
    strat = 0.5 * bench + 0.02 / 100
    eq = _equity_series(list(strat))
    bench_eq = (1 + pd.Series(bench)).cumprod() * 1_000_000
    bench_df = pd.DataFrame({"date": eq["date"], "equity": bench_eq})
    m = MetricsCalc().compute(eq, trades=[], benchmark_returns=pd.Series(bench),
                              benchmark_equity=bench_df["equity"])
    assert m.beta == pytest.approx(0.5, abs=0.1)
    assert m.alpha > 0
