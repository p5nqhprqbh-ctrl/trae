from datetime import date
import pytest
from pydantic import ValidationError
from stockbacktest.models.config import BacktestConfig


def test_backtest_config_defaults():
    cfg = BacktestConfig(
        universe=["000001.SZ"],
        start_date=date(2024, 1, 2),
        end_date=date(2024, 6, 28),
    )
    assert cfg.initial_capital == 1_000_000
    assert cfg.commission_rate == 0.0003
    assert cfg.stamp_tax_rate == 0.001
    assert cfg.slippage_bps == 5.0
    assert cfg.benchmark == "000300.SH"
    assert cfg.out_of_sample_start is None


def test_backtest_config_rejects_empty_universe():
    with pytest.raises(ValidationError):
        BacktestConfig(
            universe=[],
            start_date=date(2024, 1, 2),
            end_date=date(2024, 6, 28),
        )


def test_backtest_config_rejects_negative_capital():
    with pytest.raises(ValidationError):
        BacktestConfig(
            universe=["000001.SZ"],
            start_date=date(2024, 1, 2),
            end_date=date(2024, 6, 28),
            initial_capital=-100,
        )


def test_backtest_config_rejects_end_before_start():
    with pytest.raises(ValidationError):
        BacktestConfig(
            universe=["000001.SZ"],
            start_date=date(2024, 6, 28),
            end_date=date(2024, 1, 2),
        )
