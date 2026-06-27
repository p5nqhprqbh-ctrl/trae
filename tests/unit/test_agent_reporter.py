from datetime import date, datetime
import pandas as pd
import pytest
from stockbacktest.agents.reporter import Reporter
from stockbacktest.llm.provider import LLMResponse, TokenUsage
from stockbacktest.llm.providers.mock import MockLLMProvider
from stockbacktest.models.diagnosis import Diagnosis
from stockbacktest.models.result import BacktestResult, PerformanceMetrics, Trade
from stockbacktest.models.strategy import StrategySpec


def _metrics() -> PerformanceMetrics:
    return PerformanceMetrics(
        total_return=0.2, annual_return=0.18, sharpe_ratio=1.2,
        max_drawdown=-0.10, win_rate=0.55, profit_factor=1.5,
        turnover=2.0, benchmark_return=0.08, alpha=0.10, beta=0.95,
    )


def _result() -> BacktestResult:
    eq = pd.DataFrame({"date": [date(2024,1,2)], "equity": [1_100_000]})
    return BacktestResult(
        trades=[], equity_curve=eq, holdings=[],
        metrics=_metrics(), in_sample=True, iteration=1,
    )


def _diagnosis() -> Diagnosis:
    return Diagnosis(
        metrics_summary="good",
        identified_issues=[],
        suggested_changes=[],
        meets_criteria=True,
        overfitting_risk=0.1,
        next_action="accept",
    )


def _spec() -> StrategySpec:
    return StrategySpec(
        universe_rule={"type": "explicit", "symbols": ["000001.SZ"]},
        entry_signals=[{"name": "ma", "params": {}}],
        exit_signals=[{"name": "ma", "params": {}}],
        position_sizing={"type": "equal_weight", "max_positions": 10},
        risk_controls=[], rebalance_freq="daily", assumptions=[],
    )


def _mock_resp(content: str) -> LLMResponse:
    return LLMResponse(content=content, model="mock",
                       usage=TokenUsage(prompt_tokens=5, completion_tokens=5))


def test_reporter_returns_markdown_string():
    mock = MockLLMProvider(responses=[_mock_resp("# Report\n\n## Summary\nGood.")])
    r = Reporter(provider=mock, model="mock")
    report = r.run(_result(), _diagnosis(), _spec(), iteration_history=[])
    assert isinstance(report, str)
    assert "# Report" in report


def test_reporter_sends_system_prompt():
    mock = MockLLMProvider(responses=[_mock_resp("x")])
    r = Reporter(provider=mock, model="mock")
    r.run(_result(), _diagnosis(), _spec(), iteration_history=[])
    msgs = mock.calls[0].messages
    assert msgs[0].role == "system"
    assert "report" in msgs[0].content.lower() or "报告" in msgs[0].content


def test_reporter_includes_metrics_in_prompt():
    mock = MockLLMProvider(responses=[_mock_resp("x")])
    r = Reporter(provider=mock, model="mock")
    r.run(_result(), _diagnosis(), _spec(), iteration_history=[])
    user_msg = mock.calls[0].messages[1].content
    assert "1.2" in user_msg  # sharpe 值


def test_reporter_includes_iteration_history():
    mock = MockLLMProvider(responses=[_mock_resp("x")])
    r = Reporter(provider=mock, model="mock")
    history = [
        {"iteration": 1, "sharpe": 0.8, "next_action": "iterate"},
        {"iteration": 2, "sharpe": 1.2, "next_action": "accept"},
    ]
    r.run(_result(), _diagnosis(), _spec(), iteration_history=history)
    user_msg = mock.calls[0].messages[1].content
    assert "iteration" in user_msg.lower() or "迭代" in user_msg
