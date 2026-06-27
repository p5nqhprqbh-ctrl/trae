from pathlib import Path
from stockbacktest.prompts import load_prompt


def test_load_planner_v1():
    p = load_prompt("planner_v1")
    assert "StrategySpec" in p or "策略" in p
    assert len(p) > 50


def test_load_coder_v1():
    p = load_prompt("coder_v1")
    assert "Strategy" in p
    assert len(p) > 50


def test_load_analyst_v1():
    p = load_prompt("analyst_v1")
    assert "Diagnosis" in p or "诊断" in p
    assert len(p) > 50


def test_load_reporter_v1():
    p = load_prompt("reporter_v1")
    assert "report" in p.lower() or "报告" in p
    assert len(p) > 50


def test_load_unknown_prompt_raises():
    import pytest
    with pytest.raises(FileNotFoundError):
        load_prompt("nonexistent_v1")
