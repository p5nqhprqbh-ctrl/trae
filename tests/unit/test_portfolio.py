from datetime import date
import pytest
from stockbacktest.engine.portfolio import Portfolio
from stockbacktest.models.engine import Fill


def _buy_fill(symbol="000001.SZ", qty=100, price=10.0, commission=3.0):
    return Fill(symbol=symbol, direction="buy", quantity=qty, price=price,
                commission=commission, stamp_tax=0.0,
                timestamp=__import__("datetime").datetime(2024,1,3,9,30))


def _sell_fill(symbol="000001.SZ", qty=100, price=11.0, commission=3.3):
    return Fill(symbol=symbol, direction="sell", quantity=qty, price=price,
                commission=commission, stamp_tax=11.0 * 100 * 0.001,
                timestamp=__import__("datetime").datetime(2024,1,4,9,30))


def test_initial_portfolio():
    p = Portfolio(cash=1_000_000.0)
    assert p.cash == 1_000_000.0
    assert p.market_value() == 1_000_000.0


def test_buy_decreases_cash_and_creates_position():
    p = Portfolio(cash=1_000_000.0)
    p.apply(_buy_fill(qty=100, price=10.0, commission=3.0))
    assert p.cash == pytest.approx(1_000_000 - 1000 - 3.0)
    assert p.positions["000001.SZ"].quantity == 100
    assert p.positions["000001.SZ"].avg_cost == 10.0


def test_buy_twice_computes_weighted_avg_cost():
    p = Portfolio(cash=1_000_000.0)
    p.apply(_buy_fill(qty=100, price=10.0))
    p.apply(_buy_fill(qty=100, price=12.0))
    # avg = (100*10 + 100*12) / 200 = 11
    assert p.positions["000001.SZ"].avg_cost == pytest.approx(11.0)
    assert p.positions["000001.SZ"].quantity == 200


def test_sell_increases_cash_and_reduces_position():
    p = Portfolio(cash=1_000_000.0)
    p.apply(_buy_fill(qty=100, price=10.0))
    p.apply(_sell_fill(qty=100, price=11.0, commission=3.3))
    # cash = (1e6 - 1003) + (1100 - 3.3 - 1.1) = 998997 + 1095.6 = 1,000,092.6
    assert p.cash == pytest.approx(1_000_092.6)
    assert "000001.SZ" not in p.positions  # 清仓后移除


def test_partial_sell_keeps_position():
    p = Portfolio(cash=1_000_000.0)
    p.apply(_buy_fill(qty=100, price=10.0))
    p.apply(_sell_fill(qty=40, price=11.0, commission=1.32))
    assert p.positions["000001.SZ"].quantity == 60


def test_mark_to_market_updates_last_price():
    p = Portfolio(cash=1_000_000.0)
    p.apply(_buy_fill(qty=100, price=10.0))
    p.mark_to_market({"000001.SZ": 11.0})
    assert p.positions["000001.SZ"].last_price == 11.0
    assert p.market_value() == pytest.approx(998_997.0 + 1100.0)


def test_sell_more_than_held_raises():
    p = Portfolio(cash=1_000_000.0)
    p.apply(_buy_fill(qty=100, price=10.0))
    with pytest.raises(ValueError):
        p.apply(_sell_fill(qty=200, price=11.0))


def test_snapshot_returns_holding():
    from datetime import date as D
    p = Portfolio(cash=1_000_000.0)
    p.apply(_buy_fill(qty=100, price=10.0))
    snap = p.snapshot(D(2024, 1, 3))
    assert snap.cash == pytest.approx(998_997.0)
    assert "000001.SZ" in snap.positions
