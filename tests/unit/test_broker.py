from datetime import date, datetime
import pytest
from stockbacktest.engine.broker import Broker
from stockbacktest.engine.portfolio import Portfolio
from stockbacktest.engine.riskmgr import RiskMgr
from stockbacktest.engine.matcher import Matcher
from stockbacktest.models.engine import Bar, OrderIntent, Position


def _bar(symbol="000001.SZ", open=10.0, volume=1_000_000, d=date(2024,1,3)):
    return Bar(symbol=symbol, date=d, open=open, high=open, low=open,
               close=open, volume=volume)


def _portfolio_with(qty=0, cost=10.0, cash=1_000_000.0):
    p = Portfolio(cash=cash)
    if qty > 0:
        p.positions["000001.SZ"] = Position(symbol="000001.SZ", quantity=qty,
                                             avg_cost=cost, last_price=cost)
    return p


def _broker(max_positions=10, max_position_pct=1.0, stop_loss=None):
    return Broker(
        risk_mgr=RiskMgr(max_positions, max_position_pct, stop_loss),
        matcher=Matcher(0.0003, 0.001, 5.0),
    )


def test_buy_signal_today_fills_next_open():
    b = _broker()
    port = _portfolio_with()
    # T 日提交买入
    b.submit_with_portfolio([OrderIntent(symbol="000001.SZ", direction="buy", quantity=100)], port)
    # T 日撮合(无 pending,无 fill)
    fills_t = b.process_pending(date(2024,1,3), {"000001.SZ": _bar(open=10.0, d=date(2024,1,3))}, port)
    assert fills_t == []
    # T+1 撮合(昨日 pending 今日成交)
    fills_t1 = b.process_pending(date(2024,1,4), {"000001.SZ": _bar(open=10.5, d=date(2024,1,4))}, port)
    assert len(fills_t1) == 1
    assert fills_t1[0].price == pytest.approx(10.5 * (1 + 0.0005))
    assert port.positions["000001.SZ"].quantity == 100


def test_t_plus_1_freeze_blocks_same_day_sell():
    """A 股规则:T 日买入,T+1 才能卖出。"""
    b = _broker()
    port = _portfolio_with()
    # T 日买入
    b.submit_with_portfolio([OrderIntent(symbol="000001.SZ", direction="buy", quantity=100)], port)
    b.process_pending(date(2024,1,3), {"000001.SZ": _bar(d=date(2024,1,3))}, port)
    b.process_pending(date(2024,1,4), {"000001.SZ": _bar(d=date(2024,1,4))}, port)
    # 假设 T+1 日(1/4)尝试卖出 → 应被拒(当日买入冻结)
    # 本期简化:Broker 跟踪 last_buy_date,sell 当日不可
    b.submit_with_portfolio([OrderIntent(symbol="000001.SZ", direction="sell", quantity=100)], port)
    fills = b.process_pending(date(2024,1,4), {"000001.SZ": _bar(d=date(2024,1,4))}, port)
    assert fills == []  # T+1 卖出被冻结(1/4 当日买入)
    # T+2(1/5)卖出应成交
    fills2 = b.process_pending(date(2024,1,5), {"000001.SZ": _bar(d=date(2024,1,5))}, port)
    assert len(fills2) == 1


def test_rejected_by_riskmgr_not_submitted():
    b = _broker(max_positions=1, max_position_pct=1.0, stop_loss=None)
    port = _portfolio_with(qty=100)
    b.submit_with_portfolio([OrderIntent(symbol="600000.SH", direction="buy", quantity=100)], port)
    # 无 pending(被风控拒绝)
    fills = b.process_pending(date(2024,1,4), {"600000.SH": _bar(symbol="600000.SH")}, port)
    assert fills == []
