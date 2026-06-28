import pytest
from pydantic import ValidationError
from stockbacktest.models.strategy import (
    StrategySpec, UniverseRule, Signal, PositionSizing, RiskControl,
)


def test_universe_rule_index_constituent():
    r = UniverseRule(type="index_constituent", index="000300.SH")
    assert r.index == "000300.SH"


def test_universe_rule_explicit_list():
    r = UniverseRule(type="explicit", symbols=["000001.SZ", "600000.SH"])
    assert r.symbols == ["000001.SZ", "600000.SH"]


def test_universe_rule_explicit_requires_symbols():
    with pytest.raises(ValidationError):
        UniverseRule(type="explicit", symbols=None)


def test_signal_basic():
    s = Signal(name="ma_cross_above", params={"fast": 5, "slow": 20})
    assert s.params["fast"] == 5


def test_position_sizing_equal_weight():
    ps = PositionSizing(type="equal_weight", max_positions=10)
    assert ps.max_positions == 10


def test_risk_control_stop_loss():
    rc = RiskControl(type="stop_loss", pct=0.10)
    assert rc.pct == 0.10


def test_risk_control_stop_loss_pct_range():
    with pytest.raises(ValidationError):
        RiskControl(type="stop_loss", pct=1.5)


def test_strategy_spec_full():
    spec = StrategySpec(
        universe_rule=UniverseRule(type="index_constituent", index="000300.SH"),
        entry_signals=[Signal(name="ma_cross_above", params={"fast": 5, "slow": 20})],
        exit_signals=[Signal(name="ma_cross_below", params={"fast": 5, "slow": 20})],
        position_sizing=PositionSizing(type="equal_weight", max_positions=10),
        risk_controls=[RiskControl(type="stop_loss", pct=0.10)],
        rebalance_freq="daily",
        assumptions=["默认入场为MA5上穿MA20"],
    )
    assert spec.rebalance_freq == "daily"
    assert len(spec.entry_signals) == 1
