import json
import pytest
from stockbacktest.agents.planner import Planner
from stockbacktest.llm.provider import LLMResponse, Message, TokenUsage
from stockbacktest.llm.providers.mock import MockLLMProvider
from stockbacktest.models.strategy import StrategySpec


_VALID_RESPONSE_JSON = json.dumps({
    "universe_rule": {"type": "index_constituent", "index": "000300.SH"},
    "entry_signals": [{"name": "ma_cross_above", "params": {"fast": 5, "slow": 20}}],
    "exit_signals": [{"name": "ma_cross_below", "params": {"fast": 5, "slow": 20}}],
    "position_sizing": {"type": "equal_weight", "max_positions": 10},
    "risk_controls": [{"type": "stop_loss", "pct": 0.10}],
    "rebalance_freq": "daily",
    "assumptions": ["default entry MA5 cross above MA20"],
})


def _mock_resp(content: str) -> LLMResponse:
    return LLMResponse(content=content, model="mock",
                       usage=TokenUsage(prompt_tokens=5, completion_tokens=5))


def test_planner_returns_strategy_spec():
    mock = MockLLMProvider(responses=[_mock_resp(_VALID_RESPONSE_JSON)])
    planner = Planner(provider=mock, model="mock")
    spec = planner.run("做多20日均线上穿的沪深300成分股,等权,止损10%")
    assert isinstance(spec, StrategySpec)
    assert spec.universe_rule.index == "000300.SH"
    assert spec.entry_signals[0].name == "ma_cross_above"
    assert spec.rebalance_freq == "daily"


def test_planner_sends_system_prompt():
    mock = MockLLMProvider(responses=[_mock_resp(_VALID_RESPONSE_JSON)])
    planner = Planner(provider=mock, model="mock")
    planner.run("some strategy")
    assert len(mock.calls) == 1
    msgs = mock.calls[0].messages
    assert msgs[0].role == "system"
    assert "StrategySpec" in msgs[0].content or "策略" in msgs[0].content


def test_planner_passes_user_text_as_user_message():
    mock = MockLLMProvider(responses=[_mock_resp(_VALID_RESPONSE_JSON)])
    planner = Planner(provider=mock, model="mock")
    planner.run("MY CUSTOM STRATEGY TEXT")
    msgs = mock.calls[0].messages
    assert msgs[1].role == "user"
    assert "MY CUSTOM STRATEGY TEXT" in msgs[1].content


def test_planner_retries_on_invalid_json():
    bad = _mock_resp("not json at all")
    good = _mock_resp(_VALID_RESPONSE_JSON)
    mock = MockLLMProvider(responses=[bad, good])
    planner = Planner(provider=mock, model="mock")
    spec = planner.run("strategy")
    assert isinstance(spec, StrategySpec)
    assert len(mock.calls) == 2


def test_planner_fails_after_max_retries():
    mock = MockLLMProvider(responses=[
        _mock_resp("bad1"), _mock_resp("bad2"), _mock_resp("bad3"),
    ])
    planner = Planner(provider=mock, model="mock")
    with pytest.raises(ValueError, match="JSON"):
        planner.run("strategy")
