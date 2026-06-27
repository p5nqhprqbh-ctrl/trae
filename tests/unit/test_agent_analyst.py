import json
from datetime import date
import pandas as pd
import pytest
from stockbacktest.agents.analyst import Analyst
from stockbacktest.llm.provider import LLMResponse, TokenUsage
from stockbacktest.llm.providers.mock import MockLLMProvider
from stockbacktest.models.diagnosis import Diagnosis
from stockbacktest.models.result import BacktestResult, PerformanceMetrics
from stockbacktest.models.strategy import StrategySpec


def _metrics(**kwargs) -> PerformanceMetrics:
    defaults = dict(
        total_return=0.2, annual_return=0.18, sharpe_ratio=1.2,
        max_drawdown=-0.10, win_rate=0.55, profit_factor=1.5,
        turnover=2.0, benchmark_return=0.08, alpha=0.10, beta=0.95,
    )
    defaults.update(kwargs)
    return PerformanceMetrics(**defaults)


def _result(metrics: PerformanceMetrics, in_sample: bool = True) -> BacktestResult:
    eq = pd.DataFrame({"date": [date(2024,1,2), date(2024,1,3)],
                       "equity": [1_000_000, 1_100_000]})
    return BacktestResult(
        trades=[], equity_curve=eq, holdings=[],
        metrics=metrics, in_sample=in_sample, iteration=1,
    )


def _mock_resp(content: str) -> LLMResponse:
    return LLMResponse(content=content, model="mock",
                       usage=TokenUsage(prompt_tokens=5, completion_tokens=5))


_ACCEPT_DIAGNOSIS = json.dumps({
    "metrics_summary": "sharpe 1.2, mdd -0.10, alpha +0.10 -> good",
    "identified_issues": [],
    "suggested_changes": [],
    "meets_criteria": True,
    "overfitting_risk": 0.1,
    "next_action": "accept",
})

_ITERATE_DIAGNOSIS = json.dumps({
    "metrics_summary": "mdd too high",
    "identified_issues": [{"type": "risk", "description": "max_drawdown -0.35",
                           "evidence": "mdd=-0.35"}],
    "suggested_changes": ["add 10% stop loss"],
    "meets_criteria": False,
    "overfitting_risk": 0.3,
    "next_action": "iterate",
})


def _spec() -> StrategySpec:
    return StrategySpec(
        universe_rule={"type": "explicit", "symbols": ["000001.SZ"]},
        entry_signals=[{"name": "ma", "params": {}}],
        exit_signals=[{"name": "ma", "params": {}}],
        position_sizing={"type": "equal_weight", "max_positions": 10},
        risk_controls=[], rebalance_freq="daily", assumptions=[],
    )


def test_analyst_returns_diagnosis():
    mock = MockLLMProvider(responses=[_mock_resp(_ACCEPT_DIAGNOSIS)])
    a = Analyst(provider=mock, model="mock")
    d = a.run(_result(_metrics()), _spec())
    assert isinstance(d, Diagnosis)
    assert d.next_action == "accept"
    assert d.meets_criteria is True


def test_analyst_sends_system_prompt():
    mock = MockLLMProvider(responses=[_mock_resp(_ACCEPT_DIAGNOSIS)])
    a = Analyst(provider=mock, model="mock")
    a.run(_result(_metrics()), _spec())
    msgs = mock.calls[0].messages
    assert msgs[0].role == "system"
    assert "Diagnosis" in msgs[0].content or "诊断" in msgs[0].content


def test_analyst_includes_metrics_in_prompt():
    mock = MockLLMProvider(responses=[_mock_resp(_ACCEPT_DIAGNOSIS)])
    a = Analyst(provider=mock, model="mock")
    r = _result(_metrics(sharpe_ratio=2.5))
    a.run(r, _spec())
    user_msg = mock.calls[0].messages[1].content
    assert "2.5" in user_msg  # sharpe 值应在 prompt 中


def test_analyst_includes_out_of_sample_when_provided():
    mock = MockLLMProvider(responses=[_mock_resp(_ACCEPT_DIAGNOSIS)])
    a = Analyst(provider=mock, model="mock")
    in_s = _result(_metrics(sharpe_ratio=2.0), in_sample=True)
    out_s = _result(_metrics(sharpe_ratio=0.5), in_sample=False)
    a.run(in_s, _spec(), out_of_sample_result=out_s)
    user_msg = mock.calls[0].messages[1].content
    assert "out_of_sample" in user_msg.lower() or "样本外" in user_msg or "0.5" in user_msg


def test_analyst_retries_on_invalid_json():
    bad = _mock_resp("not json")
    good = _mock_resp(_ITERATE_DIAGNOSIS)
    mock = MockLLMProvider(responses=[bad, good])
    a = Analyst(provider=mock, model="mock")
    d = a.run(_result(_metrics()), _spec())
    assert d.next_action == "iterate"
    assert len(mock.calls) == 2
