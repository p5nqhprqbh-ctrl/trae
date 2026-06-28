"""风控闸门:在 OrderIntent 提交前过滤。"""
from stockbacktest.engine.portfolio import Portfolio
from stockbacktest.models.engine import OrderIntent


class RiskMgr:
    """本期实现:max_positions、max_position_pct、stop_loss 三项。"""

    def __init__(self, max_positions: int, max_position_pct: float,
                 stop_loss_pct: float | None):
        self.max_positions = max_positions
        self.max_position_pct = max_position_pct
        self.stop_loss_pct = stop_loss_pct

    def check(self, oi: OrderIntent, portfolio: Portfolio) -> OrderIntent | None:
        """返回(可能修改后的)OrderIntent 或 None(拒绝)。"""
        pos = portfolio.positions.get(oi.symbol)

        if oi.direction == "sell":
            # 卖出:必须持有且不超过持仓量
            if pos is None or pos.quantity < (oi.quantity or 0):
                return None
            return oi

        # 买入
        # 1. 止损触发时不允许加仓(只能卖)
        if self.stop_loss_pct is not None and pos is not None:
            loss = (pos.last_price - pos.avg_cost) / pos.avg_cost
            if loss <= -self.stop_loss_pct:
                return None

        # 2. 新增标的时检查 max_positions
        if pos is None and len(portfolio.positions) >= self.max_positions:
            return None

        # 3. target_pct 上限
        if oi.target_pct is not None and oi.target_pct > self.max_position_pct:
            oi = oi.model_copy(update={"target_pct": self.max_position_pct})

        return oi
