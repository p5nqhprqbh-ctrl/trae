from datetime import date
from stockbacktest.utils.calendar import is_trading_day, trading_days_between


def test_is_trading_day_returns_true_for_weekday():
    assert is_trading_day(date(2024, 1, 15)) is True  # 周一


def test_is_trading_day_returns_false_for_weekend():
    assert is_trading_day(date(2024, 1, 13)) is False  # 周六
    assert is_trading_day(date(2024, 1, 14)) is False  # 周日


def test_is_trading_day_returns_false_for_holiday():
    # 2024-01-01 元旦
    assert is_trading_day(date(2024, 1, 1)) is False


def test_trading_days_between_excludes_weekends_and_holidays():
    days = trading_days_between(date(2024, 1, 1), date(2024, 1, 8))
    # 排除 1/1(元旦)、1/6(周六)、1/7(周日)
    assert days == [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4),
                    date(2024, 1, 5), date(2024, 1, 8)]
