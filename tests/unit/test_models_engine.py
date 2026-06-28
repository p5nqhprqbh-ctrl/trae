from datetime import date, datetime
import pytest
from pydantic import ValidationError
from stockbacktest.models.engine import Bar, OrderIntent, Fill, Position


def test_bar_basic():
    bar = Bar(
        symbol="000001.SZ",
        date=date(2024, 1, 2),
        open=10.0, high=10.5, low=9.8, close=10.2,
        volume=1_000_000,
    )
    assert bar.symbol == "000001.SZ"
    assert bar.close == 10.2


def test_bar_rejects_negative_price():
    with pytest.raises(ValidationError):
        Bar(symbol="X", date=date(2024, 1, 2),
            open=-1, high=1, low=1, close=1, volume=1)


def test_order_intent_market_buy_by_quantity():
    oi = OrderIntent(symbol="000001.SZ", direction="buy", quantity=100)
    assert oi.order_type == "market"
    assert oi.target_pct is None


def test_order_intent_requires_quantity_or_target_pct():
    with pytest.raises(ValidationError):
        OrderIntent(symbol="000001.SZ", direction="buy", quantity=None, target_pct=None)


def test_order_intent_quantity_must_be_positive():
    with pytest.raises(ValidationError):
        OrderIntent(symbol="000001.SZ", direction="buy", quantity=-100)


def test_fill_basic():
    f = Fill(
        symbol="000001.SZ", direction="buy", quantity=100,
        price=10.05, commission=3.015, stamp_tax=0.0,
        timestamp=datetime(2024, 1, 3, 9, 30),
    )
    assert f.stamp_tax == 0.0


def test_fill_rejects_negative_quantity():
    with pytest.raises(ValidationError):
        Fill(symbol="X", direction="buy", quantity=-1, price=10,
             commission=0, stamp_tax=0, timestamp=datetime(2024, 1, 3))


def test_position_avg_cost():
    pos = Position(symbol="000001.SZ", quantity=100, avg_cost=10.0, last_price=10.5)
    assert pos.market_value() == 1050.0


def test_position_zero_quantity_market_value():
    pos = Position(symbol="000001.SZ", quantity=0, avg_cost=0.0, last_price=10.5)
    assert pos.market_value() == 0.0
