from datetime import date
import pytest
from stockbacktest.engine.backtester import Backtester
from stockbacktest.engine.strategy import Strategy, BarContext
from stockbacktest.engine.datafeed import DataFeed
from stockbacktest.models.config import BacktestConfig
from stockbacktest.models.engine import OrderIntent
from stockbacktest.models.result import BacktestResult


class BuyAndHold(Strategy):
    """第一日全仓买入第一个标的,持有到底。"""
    def __init__(self):
        self.bought = False

    def on_bar(self, ctx: BarContext):
        if not self.bought and ctx.bar.symbol == "000001.SZ":
            self.bought = True
            return [OrderIntent(symbol="000001.SZ", direction="buy", target_pct=0.99)]
        return []


@pytest.fixture
def datafeed(tmp_path, sample_bars_by_symbol):
    cache = tmp_path / "cache"
    cache.mkdir()
    for sym, df in sample_bars_by_symbol.items():
        df.to_csv(cache / f"{sym}.csv", index=False)
    return DataFeed(cache_dir=cache, use_akshare=False)


def test_backtester_runs_buy_and_hold(datafeed):
    cfg = BacktestConfig(
        universe=["000001.SZ", "000002.SZ"],
        start_date=date(2024, 1, 2),
        end_date=date(2024, 1, 29),
        initial_capital=1_000_000.0,
    )
    engine = Backtester(cfg, datafeed=datafeed)
    result = engine.run(BuyAndHold())
    assert isinstance(result, BacktestResult)
    assert result.iteration == 1
    assert len(result.trades) == 1
    assert result.trades[0].direction == "buy"
    assert len(result.equity_curve) > 0
    assert result.metrics.total_return != 0  # 价格上涨


def test_backtester_equity_starts_at_initial_capital(datafeed):
    cfg = BacktestConfig(
        universe=["000001.SZ"],
        start_date=date(2024, 1, 2),
        end_date=date(2024, 1, 15),
        initial_capital=1_000_000.0,
    )
    engine = Backtester(cfg, datafeed=datafeed)
    result = engine.run(BuyAndHold())
    assert result.equity_curve["equity"].iloc[0] == pytest.approx(1_000_000.0)


def test_backtester_holdings_recorded_each_day(datafeed):
    cfg = BacktestConfig(
        universe=["000001.SZ"],
        start_date=date(2024, 1, 2),
        end_date=date(2024, 1, 8),
    )
    engine = Backtester(cfg, datafeed=datafeed)
    result = engine.run(BuyAndHold())
    # 1/2 ~ 1/8 共 5 个交易日
    assert len(result.holdings) == 5
