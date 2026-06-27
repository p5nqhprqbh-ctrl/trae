"""数据适配层:akshare 拉取 + Parquet 缓存。测试用 CSV fallback。"""
from datetime import date
from pathlib import Path
from typing import Iterator

import pandas as pd

from stockbacktest.models.engine import Bar


class DataFeed:
    """统一行情来源。优先读 Parquet 缓存,否则 akshare(或 CSV fallback)。"""

    def __init__(self, cache_dir: Path, use_akshare: bool = True):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_akshare = use_akshare

    def fetch(self, symbols: list[str], start: date, end: date) -> dict[str, pd.DataFrame]:
        """返回 {symbol: DataFrame[date,open,high,low,close,volume]}。"""
        out: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            df = self._load_one(sym, start, end)
            if df is not None and len(df) > 0:
                out[sym] = df
        return out

    def emit_bars(
        self, symbols: list[str], start: date, end: date
    ) -> Iterator[tuple[date, dict[str, Bar]]]:
        """按日期对齐 yield (date, {symbol: Bar})。停牌标的当日缺省。"""
        data = self.fetch(symbols, start, end)
        # 合并所有日期
        all_dates: list[date] = sorted({
            d.date() for df in data.values() for d in df["date"]
            if start <= d.date() <= end
        })
        for d in all_dates:
            bar_map: dict[str, Bar] = {}
            for sym, df in data.items():
                row = df[df["date"].dt.date == d]
                if len(row) == 0:
                    continue  # 停牌
                r = row.iloc[0]
                bar_map[sym] = Bar(
                    symbol=sym, date=d,
                    open=float(r["open"]), high=float(r["high"]),
                    low=float(r["low"]), close=float(r["close"]),
                    volume=float(r["volume"]),
                )
            yield d, bar_map

    def _load_one(self, symbol: str, start: date, end: date) -> pd.DataFrame | None:
        parquet = self.cache_dir / f"{symbol}.parquet"
        if parquet.exists():
            df = pd.read_parquet(parquet)
        elif not self.use_akshare:
            # CSV fallback(测试用)
            csv = self.cache_dir / f"{symbol}.csv"
            if not csv.exists():
                return None
            df = pd.read_csv(csv, parse_dates=["date"])
            df.to_parquet(parquet, index=False)  # 缓存
        else:
            df = self._fetch_akshare(symbol)
            if df is not None:
                df.to_parquet(parquet, index=False)
        if df is None:
            return None
        df = df[(df["date"].dt.date >= start) & (df["date"].dt.date <= end)]
        return df.reset_index(drop=True)

    def _fetch_akshare(self, symbol: str) -> pd.DataFrame | None:
        """从 akshare 拉取后复权日线。返回统一 schema。"""
        try:
            import akshare as ak
        except ImportError:
            return None
        try:
            # akshare stock_zh_a_hist 接受 6 位代码
            code = symbol.split(".")[0]
            raw = ak.stock_zh_a_hist(symbol=code, period="daily",
                                     start_date="20100101", end_date="21001231",
                                     adjust="hfq")
            raw = raw.rename(columns={
                "日期": "date", "开盘": "open", "最高": "high",
                "最低": "low", "收盘": "close", "成交量": "volume",
            })
            raw["date"] = pd.to_datetime(raw["date"])
            return raw[["date", "open", "high", "low", "close", "volume"]]
        except Exception:
            return None
