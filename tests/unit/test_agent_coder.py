import json
from datetime import date
from pathlib import Path
import pytest
from stockbacktest.agents.coder import Coder
from stockbacktest.llm.provider import LLMResponse, TokenUsage
from stockbacktest.llm.providers.mock import MockLLMProvider
from stockbacktest.models.strategy import (
    StrategySpec, UniverseRule, Signal, PositionSizing, RiskControl,
)
from stockbacktest.models.strategy_code import StrategyCode


_VALID_CODE = '''import numpy as np
from stockbacktest import Strategy, BarContext, OrderIntent

class MAStrategy(Strategy):
    def on_bar(self, ctx: BarContext):
        if len(ctx.history) < 5:
            return []
        ma5 = ctx.history["close"].rolling(5).mean().iloc[-1]
        if ctx.bar.close > ma5:
            return [OrderIntent(symbol=ctx.bar.symbol, direction="buy", target_pct=0.3)]
        return []
'''

_INVALID_CODE_OS = '''import os
class BadStrategy(Strategy):
    def on_bar(self, ctx):
        return []
'''

_VALID_RESPONSE = json.dumps({
    "code": _VALID_CODE,
    "class_name": "MAStrategy",
    "dependencies": ["numpy"],
    "validation_status": "pending",
    "validation_errors": [],
})


def _spec() -> StrategySpec:
    return StrategySpec(
        universe_rule=UniverseRule(type="explicit", symbols=["000001.SZ"]),
        entry_signals=[Signal(name="ma_cross_above", params={"fast": 5, "slow": 20})],
        exit_signals=[Signal(name="ma_cross_below", params={"fast": 5, "slow": 20})],
        position_sizing=PositionSizing(type="equal_weight", max_positions=10),
        risk_controls=[RiskControl(type="stop_loss", pct=0.10)],
        rebalance_freq="daily",
        assumptions=[],
    )


@pytest.fixture
def data_dir(tmp_path, sample_bars_by_symbol):
    for sym, df in sample_bars_by_symbol.items():
        df.to_csv(tmp_path / f"{sym}.csv", index=False)
    return tmp_path


def _mock_resp(content: str) -> LLMResponse:
    return LLMResponse(content=content, model="mock",
                       usage=TokenUsage(prompt_tokens=5, completion_tokens=5))


def test_coder_returns_strategy_code(data_dir):
    mock = MockLLMProvider(responses=[_mock_resp(_VALID_RESPONSE)])
    coder = Coder(provider=mock, model="mock", data_cache_dir=data_dir)
    code = coder.run(_spec(), symbols=["000001.SZ"],
                     start=date(2024, 1, 2), end=date(2024, 1, 8))
    assert isinstance(code, StrategyCode)
    assert code.validation_status == "passed"
    assert "MAStrategy" in code.code


def test_coder_sends_system_prompt_with_spec(data_dir):
    mock = MockLLMProvider(responses=[_mock_resp(_VALID_RESPONSE)])
    coder = Coder(provider=mock, model="mock", data_cache_dir=data_dir)
    coder.run(_spec(), symbols=["000001.SZ"],
              start=date(2024, 1, 2), end=date(2024, 1, 8))
    msgs = mock.calls[0].messages
    assert msgs[0].role == "system"
    assert msgs[1].role == "user"
    # spec 应被序列化进 prompt
    assert "000001.SZ" in msgs[1].content or "explicit" in msgs[1].content


def test_coder_retries_on_sandbox_failure(data_dir):
    """第一次返回危险代码,第二次返回有效代码 → 应重试并最终通过。"""
    bad_resp = _mock_resp(json.dumps({
        "code": _INVALID_CODE_OS, "class_name": "BadStrategy",
        "dependencies": [], "validation_status": "pending", "validation_errors": [],
    }))
    good_resp = _mock_resp(_VALID_RESPONSE)
    mock = MockLLMProvider(responses=[bad_resp, good_resp])
    coder = Coder(provider=mock, model="mock", data_cache_dir=data_dir,
                  max_sandbox_retries=2)
    code = coder.run(_spec(), symbols=["000001.SZ"],
                     start=date(2024, 1, 2), end=date(2024, 1, 8))
    assert code.validation_status == "passed"
    assert len(mock.calls) == 2  # 第一次失败,第二次成功


def test_coder_marks_failed_after_max_retries(data_dir):
    """连续 max_sandbox_retries+1 次失败 → 标记 failed。"""
    bad_resp = _mock_resp(json.dumps({
        "code": _INVALID_CODE_OS, "class_name": "BadStrategy",
        "dependencies": [], "validation_status": "pending", "validation_errors": [],
    }))
    mock = MockLLMProvider(responses=[bad_resp, bad_resp, bad_resp])
    coder = Coder(provider=mock, model="mock", data_cache_dir=data_dir,
                  max_sandbox_retries=2)
    code = coder.run(_spec(), symbols=["000001.SZ"],
                     start=date(2024, 1, 2), end=date(2024, 1, 8))
    assert code.validation_status == "failed"
    assert len(code.validation_errors) > 0


def test_strategy_code_model():
    c = StrategyCode(code="x", class_name="Y", dependencies=[],
                    validation_status="pending", validation_errors=[])
    assert c.class_name == "Y"
