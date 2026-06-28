"""绩效指标计算。纯函数式,基于净值序列 + 交易记录。"""
import numpy as np
import pandas as pd

from stockbacktest.models.result import PerformanceMetrics, Trade

_RISK_FREE_ANNUAL = 0.02  # 无风险利率默认 2%
_TRADING_DAYS = 252


class MetricsCalc:
    """计算所有 PerformanceMetrics 字段。"""

    def compute(
        self,
        equity_curve: pd.DataFrame,
        trades: list[Trade],
        benchmark_returns: pd.Series,
        trade_pnls: list[float] | None = None,
        benchmark_equity: pd.Series | None = None,
    ) -> PerformanceMetrics:
        eq = equity_curve["equity"].astype(float)
        daily_ret = eq.pct_change().dropna()

        total_return = eq.iloc[-1] / eq.iloc[0] - 1 if len(eq) > 1 else 0.0
        n_days = len(eq) - 1
        annual_return = (1 + total_return) ** (_TRADING_DAYS / max(n_days, 1)) - 1 if n_days > 0 else 0.0

        # 夏普
        if daily_ret.std() > 0:
            sharpe = (daily_ret.mean() - _RISK_FREE_ANNUAL / _TRADING_DAYS) / daily_ret.std() * np.sqrt(_TRADING_DAYS)
        else:
            sharpe = 0.0

        # 最大回撤
        cummax = eq.cummax()
        drawdown = eq / cummax - 1
        max_dd = float(drawdown.min()) if len(drawdown) > 0 else 0.0

        # 胜率与盈亏比(基于 trade_pnls)
        if trade_pnls:
            wins = [p for p in trade_pnls if p > 0]
            losses = [p for p in trade_pnls if p < 0]
            win_rate = len(wins) / len(trade_pnls)
            profit_factor = (sum(wins) / abs(sum(losses))) if losses else float("inf")
        else:
            win_rate = 0.0
            profit_factor = 0.0

        # 换手率(简化:成交额 / 平均市值)
        turnover = 0.0  # 由 Backtester 注入或此处从 trades 估算
        if len(eq) > 1:
            avg_mv = eq.mean()
            gross = sum(t.price * t.quantity for t in trades)
            turnover = (2 * gross) / avg_mv if avg_mv > 0 else 0.0

        bench_ret = float(benchmark_returns.sum()) if len(benchmark_returns) > 0 else 0.0

        # alpha/beta(回归)
        alpha, beta = 0.0, 0.0
        if benchmark_equity is not None and len(benchmark_equity) == len(eq):
            bench_ret_series = benchmark_equity.pct_change().dropna().reset_index(drop=True)
            dr = daily_ret.reset_index(drop=True)
            n = min(len(dr), len(bench_ret_series))
            if n >= 2 and dr.std() > 0 and bench_ret_series.std() > 0:
                # Align by time: take last n of strategy returns to match
                # benchmark returns (which may be shifted if benchmark_equity
                # omits the initial value).
                dr = dr.iloc[-n:]
                br = bench_ret_series.iloc[:n]
                cov = np.cov(dr, br)[0, 1]
                beta = float(cov / br.var())
                alpha = float(dr.mean() - beta * br.mean()) * _TRADING_DAYS

        return PerformanceMetrics(
            total_return=float(total_return),
            annual_return=float(annual_return),
            sharpe_ratio=float(sharpe),
            max_drawdown=float(max_dd),
            win_rate=float(win_rate),
            profit_factor=float(profit_factor),
            turnover=float(turnover),
            benchmark_return=float(bench_ret),
            alpha=float(alpha),
            beta=float(beta),
        )
