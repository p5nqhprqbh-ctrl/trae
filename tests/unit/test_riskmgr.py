from datetime import date
import pytest
from stockbacktest.engine.riskmgr import RiskMgr
from stockbacktest.engine.portfolio import Portfolio
from stockbacktest.models.engine import OrderIntent, Position


def _portfolio_with_position(qty=100, cost=10.0, price=10.0, cash=1_000_000.0):
    p = Portfolio(cash=cash)
    p.positions["000001.SZ"] = Position(symbol="000001.SZ", quantity=qty,
                                         avg_cost=cost, last_price=price)
    return p


def test_max_positions_rejects_new_buy_when_full():
    rm = RiskMgr(max_positions=1, max_position_pct=1.0, stop_loss_pct=None)
    port = _portfolio_with_position()
    oi = OrderIntent(symbol="600000.SH", direction="buy", quantity=100)
    approved = rm.check(oi, port)
    assert approved is None  # 已持 1 个标的,不允许新增


def test_max_positions_allows_buy_into_empty():
    rm = RiskMgr(max_positions=1, max_position_pct=1.0, stop_loss_pct=None)
    port = Portfolio(cash=1_000_000.0)
    oi = OrderIntent(symbol="000001.SZ", direction="buy", quantity=100)
    assert rm.check(oi, port) is not None


def test_max_position_pct_caps_quantity():
    rm = RiskMgr(max_positions=10, max_position_pct=0.3, stop_loss_pct=None)
    port = Portfolio(cash=1_000_000.0)
    # target_pct 0.5 > 上限 0.3 → 应被压到 0.3
    oi = OrderIntent(symbol="000001.SZ", direction="buy", target_pct=0.5)
    approved = rm.check(oi, port)
    assert approved.target_pct == pytest.approx(0.3)


def test_stop_loss_blocks_buy_when_position_below_stop():
    rm = RiskMgr(max_positions=10, max_position_pct=1.0, stop_loss_pct=0.10)
    # 持仓成本 10,现价 8.5(跌 15%)→ 已触发止损,禁止加仓
    port = _portfolio_with_position(qty=100, cost=10.0, price=8.5)
    oi = OrderIntent(symbol="000001.SZ", direction="buy", quantity=10)
    assert rm.check(oi, port) is None


def test_stop_loss_allows_sell_to_exit():
    rm = RiskMgr(max_positions=10, max_position_pct=1.0, stop_loss_pct=0.10)
    port = _portfolio_with_position(qty=100, cost=10.0, price=8.5)
    oi = OrderIntent(symbol="000001.SZ", direction="sell", quantity=100)
    assert rm.check(oi, port) is not None


def test_sell_not_held_rejected():
    rm = RiskMgr(max_positions=10, max_position_pct=1.0, stop_loss_pct=None)
    port = Portfolio(cash=1_000_000.0)
    oi = OrderIntent(symbol="000001.SZ", direction="sell", quantity=100)
    assert rm.check(oi, port) is None
