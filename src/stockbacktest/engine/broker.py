"""订单管理:T+1 冻结、pending→filled 生命周期。"""
from datetime import date

from stockbacktest.engine.matcher import Matcher
from stockbacktest.engine.portfolio import Portfolio
from stockbacktest.engine.riskmgr import RiskMgr
from stockbacktest.models.engine import Bar, Fill, OrderIntent


class Broker:
    """接收 OrderIntent → 风控 → 暂存 → 次日撮合。跟踪 T+1 冻结。"""

    def __init__(self, risk_mgr: RiskMgr, matcher: Matcher):
        self.risk_mgr = risk_mgr
        self.matcher = matcher
        self._pending: list[OrderIntent] = []       # 可撮合队列(昨日及之前提交)
        self._new_orders: list[OrderIntent] = []    # 当日新提交,次日进入 _pending
        # symbol -> 最近一次买入成交日(T+1 冻结依据)
        self._last_buy_fill_date: dict[str, date] = {}

    def submit(self, intents: list[OrderIntent]) -> None:
        """T 日提交:经风控过滤后进入 new_orders(次日撮合)。"""
        for oi in intents:
            # T+1 检查:卖出标的若当日才买入,冻结
            if oi.direction == "sell":
                last_buy = self._last_buy_fill_date.get(oi.symbol)
                # 检查将在 process_pending 中按成交日判断
            approved = self.risk_mgr.check(oi, portfolio=self._peek_portfolio())
            if approved is not None:
                self._new_orders.append(approved)

    # 注:Broker 需访问 Portfolio 做风控;通过 process_pending 传入。
    # 为 submit 阶段提供 portfolio,改用显式参数:
    def submit_with_portfolio(self, intents: list[OrderIntent],
                             portfolio: Portfolio) -> None:
        for oi in intents:
            approved = self.risk_mgr.check(oi, portfolio)
            if approved is not None:
                self._new_orders.append(approved)

    # 兼容旧接口(无 portfolio 时跳过风控,仅供测试)
    def _peek_portfolio(self) -> Portfolio:
        return Portfolio(cash=0.0)

    def process_pending(self, today: date, bars: dict[str, Bar],
                        portfolio: Portfolio) -> list[Fill]:
        """次日撮合 pending 订单,返回当日成交列表。"""
        fills: list[Fill] = []
        remaining: list[OrderIntent] = []
        for oi in self._pending:
            bar = bars.get(oi.symbol)
            if bar is None:
                remaining.append(oi)  # 停牌,继续挂单
                continue
            # T+1 冻结:卖出标的若今日才买入成交,不可卖
            if oi.direction == "sell":
                last_buy = self._last_buy_fill_date.get(oi.symbol)
                if last_buy == today:
                    remaining.append(oi)
                    continue
            fill = self.matcher.fill(oi, bar)
            if fill is None:
                remaining.append(oi)  # 未成交(限价未到/无成交量)
                continue
            portfolio.apply(fill)
            if fill.direction == "buy":
                self._last_buy_fill_date[oi.symbol] = today
            fills.append(fill)
        self._pending = remaining
        # 当日新提交的订单进入 pending,留待下一日撮合(T+1 成交)
        self._pending.extend(self._new_orders)
        self._new_orders = []
        return fills

    @property
    def pending(self) -> list[OrderIntent]:
        return list(self._pending)
