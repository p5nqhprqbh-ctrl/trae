"""账户/持仓状态机。纯逻辑,不依赖外部服务。"""
from datetime import date

from stockbacktest.models.engine import Fill, Position
from stockbacktest.models.result import Holding


class Portfolio:
    """账户状态:现金 + 持仓。撮合后调用 apply 更新。"""

    def __init__(self, cash: float):
        self.cash = cash
        self.positions: dict[str, Position] = {}

    def apply(self, fill: Fill) -> None:
        """应用一笔成交,更新现金与持仓。"""
        cost = fill.price * fill.quantity
        if fill.direction == "buy":
            self.cash -= cost + fill.commission
            pos = self.positions.get(fill.symbol)
            if pos is None:
                self.positions[fill.symbol] = Position(
                    symbol=fill.symbol, quantity=fill.quantity,
                    avg_cost=fill.price, last_price=fill.price,
                )
            else:
                new_qty = pos.quantity + fill.quantity
                new_avg = (pos.quantity * pos.avg_cost + fill.quantity * fill.price) / new_qty
                pos.quantity = new_qty
                pos.avg_cost = new_avg
        else:  # sell
            pos = self.positions.get(fill.symbol)
            if pos is None or pos.quantity < fill.quantity:
                raise ValueError(f"卖出超过持仓: {fill.symbol} 持仓 {pos.quantity if pos else 0} 卖 {fill.quantity}")
            proceeds = cost - fill.commission - fill.stamp_tax
            self.cash += proceeds
            pos.quantity -= fill.quantity
            if pos.quantity == 0:
                del self.positions[fill.symbol]

    def mark_to_market(self, prices: dict[str, float]) -> None:
        """用最新价更新持仓的 last_price。"""
        for symbol, price in prices.items():
            if symbol in self.positions:
                self.positions[symbol].last_price = price

    def market_value(self) -> float:
        """总市值(现金 + 持仓)。"""
        return self.cash + sum(p.market_value() for p in self.positions.values())

    def position_value(self, symbol: str) -> float:
        pos = self.positions.get(symbol)
        return pos.market_value() if pos else 0.0

    def snapshot(self, d: date) -> Holding:
        """生成当日持仓快照。"""
        return Holding(
            date=d, cash=self.cash,
            positions={s: (p.quantity, p.avg_cost) for s, p in self.positions.items()},
        )
