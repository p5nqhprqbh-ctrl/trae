from pathlib import Path
import pandas as pd
import pytest


@pytest.fixture
def sample_bars() -> pd.DataFrame:
    """加载固定测试数据(2 标的 × 20 交易日)。"""
    path = Path(__file__).parent / "fixtures" / "sample_bars.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    return df


@pytest.fixture
def sample_bars_by_symbol(sample_bars) -> dict[str, pd.DataFrame]:
    """按 symbol 分组的行情。"""
    return {sym: g.reset_index(drop=True) for sym, g in sample_bars.groupby("symbol")}
