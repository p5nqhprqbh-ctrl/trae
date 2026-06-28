"""回测引擎主类:编排 DataFeed/Strategy/Broker/Portfolio/MetricsCalc。"""
from datetime import date

import pandas as pd

from stockbacktest.engine.broker import Broker
from stockbacktest.engine.datafeed import DataFeed
from stockbacktest.engine.matcher import Matcher
from stockbacktest.engine.metrics import MetricsCalc
from stockbacktest.engine.portfolio import Portfolio
from stockbacktest.engine.riskmgr import RiskMgr
from stockbacktest.engine.strategy import BarContext, SessionContext, Strategy
from stockbacktest.models.config import BacktestConfig
from stockbacktest.models.engine import Bar, OrderIntent
from stockbacktest.models.result import BacktestResult, Holding, Trade


class Backtester:
    """事件驱动回测引擎。"""

    def __init__(self, config: BacktestConfig, datafeed: DataFeed,
                 max_positions: int = 10, max_position_pct: float = 0.3,
                 stop_loss_pct: float | None = None):
        self.config = config
        self.datafeed = datafeed
        self.max_positions = max_positions
        self.max_position_pct = max_position_pct
        self.stop_loss_pct = stop_loss_pct

    def run(self, strategy: Strategy, iteration: int = 1,
            in_sample: bool = True) -> BacktestResult:
        cfg = self.config
        portfolio = Portfolio(cash=cfg.initial_capital)
        broker = Broker(
            risk_mgr=RiskMgr(self.max_positions, self.max_position_pct, self.stop_loss_pct),
            matcher=Matcher(cfg.commission_rate, cfg.stamp_tax_rate, cfg.slippage_bps),
        )

        # 准备历史行情(供 strategy.history 使用)
        all_bars = self.datafeed.fetch(cfg.universe, cfg.start_date, cfg.end_date)
        universe = list(all_bars.keys())

        sess_ctx = SessionContext(universe=universe, start_date=cfg.start_date,
                                  end_date=cfg.end_date)
        strategy.on_session_start(sess_ctx)

        trades: list[Trade] = []
        equity_records: list[dict[str, object]] = []
        holdings: list[Holding] = []

        # 按日推进
        for today, bar_map in self.datafeed.emit_bars(
            cfg.universe, cfg.start_date, cfg.end_date
        ):
            # 1. 撮合昨日 pending(T+1 成交)
            fills = broker.process_pending(today, bar_map, portfolio)
            for f in fills:
                trades.append(Trade(
                    symbol=f.symbol, direction=f.direction, quantity=f.quantity,
                    price=f.price, commission=f.commission, stamp_tax=f.stamp_tax,
                    timestamp=f.timestamp,
                ))

            # 2. mark-to-market
            portfolio.mark_to_market({s: b.close for s, b in bar_map.items()})

            # 3. 调用 strategy.on_bar(每个标的)
            intents: list[OrderIntent] = []
            for sym, bar in bar_map.items():
                history = self._history_up_to(all_bars, sym, today)
                ctx = BarContext(date=today, bar=bar, history=history,
                                 portfolio=portfolio, universe=universe)
                intents.extend(strategy.on_bar(ctx))

            # 4. 提交新订单(经风控 → pending)
            resolved = self._resolve_intents(intents, portfolio, bar_map)
            broker.submit_with_portfolio(resolved, portfolio)

            # 5. 记录净值与持仓
            equity_records.append({"date": today, "equity": portfolio.market_value()})
            holdings.append(portfolio.snapshot(today))

        strategy.on_session_end(sess_ctx)

        # 构造结果
        equity_curve = pd.DataFrame(equity_records)
        if len(equity_curve) == 0:
            equity_curve = pd.DataFrame(
                {"date": [cfg.start_date], "equity": [cfg.initial_capital]}
            )

        # 基准收益(简化:用 universe 第一个标的或固定 0)
        bench_ret = pd.Series([0.0] * max(len(equity_curve) - 1, 0))

        metrics = MetricsCalc().compute(equity_curve, trades, bench_ret)
        return BacktestResult(
            trades=trades, equity_curve=equity_curve, holdings=holdings,
            metrics=metrics, in_sample=in_sample, iteration=iteration,
        )

    def _resolve_intents(self, intents: list[OrderIntent], portfolio: Portfolio,
                         bar_map: dict[str, Bar]) -> list[OrderIntent]:
        """把 target_pct 意图转换为具体数量(用当前 bar 收盘价估值)。"""
        resolved: list[OrderIntent] = []
        for oi in intents:
            if oi.target_pct is not None and oi.quantity is None:
                bar = bar_map.get(oi.symbol)
                if bar is None or bar.close <= 0:
                    continue
                pct = min(oi.target_pct, self.max_position_pct)
                target_value = pct * portfolio.market_value()
                qty = int(target_value / bar.close)
                if qty > 0:
                    oi = oi.model_copy(update={"quantity": qty, "target_pct": None})
                else:
                    continue
            resolved.append(oi)
        return resolved

    def _history_up_to(self, all_bars: dict[str, pd.DataFrame], symbol: str,
                       today: date) -> pd.DataFrame:
        """返回某标的截至 today(含)的行情历史。"""
        df = all_bars.get(symbol)
        if df is None:
            return pd.DataFrame()
        return df[df["date"].dt.date <= today].reset_index(drop=True)
