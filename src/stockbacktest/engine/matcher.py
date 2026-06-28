"""撮合器:把 OrderIntent 在指定 bar 上撮合为 Fill(或 None 表示未成交)。"""
from datetime import datetime

from stockbacktest.models.engine import Bar, Fill, OrderIntent

# 单笔成交不超过当日成交量的比例
_MAX_VOLUME_PCT = 0.25
# 佣金最低值(元)
_MIN_COMMISSION = 5.0


class Matcher:
    """撮合规则:市价单按 open+滑点成交;限价单按 low/high 触发;
    成交量限制 25%。涨跌停由调用方通过 bar 缺失处理(本期简化)。"""

    def __init__(self, commission_rate: float, stamp_tax_rate: float,
                 slippage_bps: float):
        self.commission_rate = commission_rate
        self.stamp_tax_rate = stamp_tax_rate
        self.slippage_bps = slippage_bps

    def fill(self, oi: OrderIntent, bar: Bar, timestamp: datetime | None = None):
        """返回 Fill 或 None(未成交)。"""
        if bar.volume <= 0:
            return None

        # 计算成交价
        if oi.order_type == "market":
            slip = self.slippage_bps / 10_000.0
            price = bar.open * (1 + slip) if oi.direction == "buy" else bar.open * (1 - slip)
        else:  # limit
            lp = oi.limit_price
            if lp is None:
                return None
            if oi.direction == "buy" and bar.low > lp:
                return None
            if oi.direction == "sell" and bar.high < lp:
                return None
            price = lp

        # 成交量限制
        max_qty = int(bar.volume * _MAX_VOLUME_PCT)
        qty = min(oi.quantity, max_qty) if oi.quantity else 0
        if qty <= 0:
            return None

        gross = price * qty
        commission = max(_MIN_COMMISSION, gross * self.commission_rate)
        stamp_tax = gross * self.stamp_tax_rate if oi.direction == "sell" else 0.0

        return Fill(
            symbol=oi.symbol, direction=oi.direction, quantity=qty,
            price=price, commission=commission, stamp_tax=stamp_tax,
            timestamp=timestamp or datetime.combine(bar.date, datetime.min.time()),
        )
