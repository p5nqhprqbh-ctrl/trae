import pytest
from pydantic import ValidationError
from stockbacktest.models.diagnosis import Diagnosis, Issue


def test_issue_basic():
    i = Issue(type="risk", description="max_drawdown too high", evidence="mdd=-0.35")
    assert i.type == "risk"
    assert "drawdown" in i.description


def test_issue_type_literal():
    with pytest.raises(ValidationError):
        Issue(type="unknown_type", description="x")


def test_diagnosis_basic():
    d = Diagnosis(
        metrics_summary="sharpe 1.2, mdd -0.15",
        identified_issues=[
            Issue(type="risk", description="stop loss missing", evidence="no risk control"),
        ],
        suggested_changes=["add 10% stop loss"],
        meets_criteria=False,
        overfitting_risk=0.2,
        next_action="iterate",
    )
    assert d.next_action == "iterate"
    assert len(d.identified_issues) == 1


def test_diagnosis_next_action_literal():
    with pytest.raises(ValidationError):
        Diagnosis(
            metrics_summary="x",
            identified_issues=[],
            suggested_changes=[],
            meets_criteria=False,
            overfitting_risk=0.0,
            next_action="unknown",
        )


def test_diagnosis_overfitting_risk_range():
    with pytest.raises(ValidationError):
        Diagnosis(
            metrics_summary="x",
            identified_issues=[],
            suggested_changes=[],
            meets_criteria=False,
            overfitting_risk=1.5,
            next_action="accept",
        )


def test_diagnosis_accept_when_meets_criteria():
    """meets_criteria=True 时,next_action 应为 accept(语义约束)。"""
    d = Diagnosis(
        metrics_summary="ok",
        identified_issues=[],
        suggested_changes=[],
        meets_criteria=True,
        overfitting_risk=0.0,
        next_action="accept",
    )
    assert d.meets_criteria is True
