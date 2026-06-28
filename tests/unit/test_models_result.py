from datetime import date, datetime
import pandas as pd
import pytest
from pydantic import ValidationError
from stockbacktest.models.result import (
    PerformanceMetrics, Trade, Holding, BacktestResult,
)


def test_performance_metrics_basic():
    m = PerformanceMetrics(
        total_return=0.20, annual_return=0.18, sharpe_ratio=1.2,
        max_drawdown=-0.10, win_rate=0.55, profit_factor=1.5,
        turnover=2.3, benchmark_return=0.08, alpha=0.10, beta=0.95,
    )
    assert m.sharpe_ratio == 1.2


def test_trade_basic():
    t = Trade(
        symbol="000001.SZ", direction="buy", quantity=100,
        price=10.0, commission=3.0, stamp_tax=0.0,
        timestamp=datetime(2024, 1, 3, 9, 30),
    )
    assert t.direction == "buy"


def test_holding_snapshot():
    h = Holding(date=date(2024, 1, 3), cash=900_000,
                positions={"000001.SZ": (100, 10.0)})
    assert h.cash == 900_000


def test_backtest_result_with_dataframe():
    eq = pd.DataFrame({"date": [date(2024, 1, 3)], "equity": [1_000_100]})
    res = BacktestResult(
        trades=[], equity_curve=eq, holdings=[],
        metrics=PerformanceMetrics(
            total_return=0, annual_return=0, sharpe_ratio=0,
            max_drawdown=0, win_rate=0, profit_factor=0,
            turnover=0, benchmark_return=0, alpha=0, beta=0,
        ),
        in_sample=True, iteration=1,
    )
    assert res.iteration == 1
    assert len(res.equity_curve) == 1


def test_backtest_result_rejects_negative_iteration():
    eq = pd.DataFrame()
    with pytest.raises(ValidationError):
        BacktestResult(
            trades=[], equity_curve=eq, holdings=[],
            metrics=PerformanceMetrics(
                total_return=0, annual_return=0, sharpe_ratio=0,
                max_drawdown=0, win_rate=0, profit_factor=0,
                turnover=0, benchmark_return=0, alpha=0, beta=0,
            ),
            in_sample=True, iteration=0,
        )
