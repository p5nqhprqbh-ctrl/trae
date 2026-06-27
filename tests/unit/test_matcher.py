from datetime import date, datetime
import pytest
from stockbacktest.engine.matcher import Matcher
from stockbacktest.models.engine import Bar, OrderIntent


def _bar(symbol="000001.SZ", open=10.0, high=10.5, low=9.8, close=10.2,
         volume=1_000_000, d=date(2024, 1, 3)):
    return Bar(symbol=symbol, date=d, open=open, high=high, low=low,
               close=close, volume=volume)


def test_buy_fills_at_open_plus_slippage():
    m = Matcher(commission_rate=0.0003, stamp_tax_rate=0.001, slippage_bps=5.0)
    oi = OrderIntent(symbol="000001.SZ", direction="buy", quantity=100)
    fill = m.fill(oi, _bar(open=10.0))
    # slippage = 5bps = 0.0005, price = 10 * (1 + 0.0005) = 10.005
    assert fill.price == pytest.approx(10.005)
    assert fill.direction == "buy"
    assert fill.quantity == 100
    # commission = max(5, 10.005 * 100 * 0.0003) = max(5, 0.30015) = 5
    assert fill.commission == pytest.approx(5.0)
    assert fill.stamp_tax == 0.0


def test_sell_fills_at_open_minus_slippage_and_charges_stamp_tax():
    m = Matcher(commission_rate=0.0003, stamp_tax_rate=0.001, slippage_bps=5.0)
    oi = OrderIntent(symbol="000001.SZ", direction="sell", quantity=100)
    fill = m.fill(oi, _bar(open=10.0))
    # price = 10 * (1 - 0.0005) = 9.995
    assert fill.price == pytest.approx(9.995)
    # commission = max(5, 9.995 * 100 * 0.0003) = 5
    assert fill.commission == pytest.approx(5.0)
    # stamp_tax = 9.995 * 100 * 0.001 = 0.9995
    assert fill.stamp_tax == pytest.approx(0.9995)


def test_large_buy_capped_at_volume_pct():
    m = Matcher(commission_rate=0.0003, stamp_tax_rate=0.001, slippage_bps=5.0)
    oi = OrderIntent(symbol="000001.SZ", direction="buy", quantity=500_000)
    fill = m.fill(oi, _bar(open=10.0, volume=1_000_000))
    # 成交量上限 25%: 250_000 股
    assert fill.quantity == 250_000


def test_limit_order_not_filled_if_price_not_reached():
    m = Matcher(commission_rate=0.0003, stamp_tax_rate=0.001, slippage_bps=5.0)
    oi = OrderIntent(symbol="000001.SZ", direction="buy", quantity=100,
                     order_type="limit", limit_price=9.0)
    fill = m.fill(oi, _bar(open=10.0, low=9.5))
    assert fill is None  # 当日 low 9.5 > 限价 9.0,未成交


def test_limit_order_filled_when_price_reached():
    m = Matcher(commission_rate=0.0003, stamp_tax_rate=0.001, slippage_bps=5.0)
    oi = OrderIntent(symbol="000001.SZ", direction="buy", quantity=100,
                     order_type="limit", limit_price=9.5)
    fill = m.fill(oi, _bar(open=10.0, low=9.4))
    assert fill is not None
    assert fill.price == pytest.approx(9.5)  # 限价成交


def test_fill_returns_none_when_bar_volume_zero():
    """停牌(无 bar)场景由调用方跳过,此处仅保护 volume=0。"""
    m = Matcher(commission_rate=0.0003, stamp_tax_rate=0.001, slippage_bps=5.0)
    oi = OrderIntent(symbol="000001.SZ", direction="buy", quantity=100)
    fill = m.fill(oi, _bar(volume=0))
    assert fill is None
