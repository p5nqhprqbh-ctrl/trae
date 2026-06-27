from datetime import date
from pathlib import Path
import pandas as pd
import pytest
from stockbacktest.engine.datafeed import DataFeed


def test_load_from_csv_fallback(tmp_path, sample_bars_by_symbol):
    """当无 akshare 时,从 CSV 加载(测试用)。"""
    # 写入 CSV 缓存
    for sym, df in sample_bars_by_symbol.items():
        df.to_csv(tmp_path / f"{sym}.csv", index=False)
    feed = DataFeed(cache_dir=tmp_path, use_akshare=False)
    bars = feed.fetch(["000001.SZ"], date(2024, 1, 2), date(2024, 1, 15))
    assert "000001.SZ" in bars
    assert len(bars["000001.SZ"]) == 10  # 1/2 ~ 1/15 共 10 个交易日


def test_emit_bars_aligned_by_date(tmp_path, sample_bars_by_symbol):
    """emit_bars 按日期对齐 yield Bar。"""
    for sym, df in sample_bars_by_symbol.items():
        df.to_csv(tmp_path / f"{sym}.csv", index=False)
    feed = DataFeed(cache_dir=tmp_path, use_akshare=False)
    dates = []
    for d, bar_map in feed.emit_bars(["000001.SZ", "000002.SZ"],
                                      date(2024, 1, 2), date(2024, 1, 4)):
        dates.append(d)
        assert set(bar_map.keys()) == {"000001.SZ", "000002.SZ"}
    assert dates == [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]


def test_missing_symbol_skipped(tmp_path, sample_bars_by_symbol):
    """无数据的标的在 emit_bars 中跳过(不出现在 bar_map)。"""
    for sym, df in sample_bars_by_symbol.items():
        df.to_csv(tmp_path / f"{sym}.csv", index=False)
    feed = DataFeed(cache_dir=tmp_path, use_akshare=False)
    for d, bar_map in feed.emit_bars(["000001.SZ", "999999.SZ"],
                                      date(2024, 1, 2), date(2024, 1, 3)):
        assert "000001.SZ" in bar_map
        assert "999999.SZ" not in bar_map
        break


def test_parquet_cache_written(tmp_path, sample_bars_by_symbol):
    """fetch 后写入 Parquet 缓存。"""
    cache = tmp_path / "cache"
    cache.mkdir()
    for sym, df in sample_bars_by_symbol.items():
        df.to_csv(cache / f"{sym}.csv", index=False)
    feed = DataFeed(cache_dir=cache, use_akshare=False)
    feed.fetch(["000001.SZ"], date(2024, 1, 2), date(2024, 1, 5))
    parquet = tmp_path / "cache" / "000001.SZ.parquet"
    assert parquet.exists()
    df = pd.read_parquet(parquet)
    assert len(df) > 0
