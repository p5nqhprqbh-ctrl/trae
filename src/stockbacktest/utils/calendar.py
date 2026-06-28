"""交易日历:周末 + 固定节假日过滤。节假日表为本期简化版(2024 年)。"""
from datetime import date, timedelta

# 2024 年 A 股主要节假日(简化版;完整版本可后续接入 akshare 交易日历)
_HOLIDAYS_2024 = {
    date(2024, 1, 1),                          # 元旦
    date(2024, 2, 9), date(2024, 2, 12), date(2024, 2, 13),
    date(2024, 2, 14), date(2024, 2, 15), date(2024, 2, 16),  # 春节
    date(2024, 4, 4), date(2024, 4, 5),        # 清明
    date(2024, 5, 1), date(2024, 5, 2), date(2024, 5, 3),  # 劳动节
    date(2024, 6, 10),                          # 端午
    date(2024, 9, 16), date(2024, 9, 17),       # 中秋
    date(2024, 10, 1), date(2024, 10, 2), date(2024, 10, 3),
    date(2024, 10, 4), date(2024, 10, 7),       # 国庆
}


def is_trading_day(d: date) -> bool:
    """True 若 d 为交易日(工作日且非节假日)。"""
    if d.weekday() >= 5:  # 5=周六, 6=周日
        return False
    return d not in _HOLIDAYS_2024


def trading_days_between(start: date, end: date) -> list[date]:
    """返回 [start, end] 闭区间内所有交易日,升序。"""
    out: list[date] = []
    cur = start
    while cur <= end:
        if is_trading_day(cur):
            out.append(cur)
        cur += timedelta(days=1)
    return out
