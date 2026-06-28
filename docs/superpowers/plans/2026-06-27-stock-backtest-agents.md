# 股票回测系统 - LLM Agents 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 基于 Plan 2 的 `BaseAgent` 与 `SandboxPipeline`,实现 4 个专职 LLM agents(Planner / Strategy Coder / Analyst / Reporter),各产出结构化的策略规格、可执行策略代码、策略诊断、回测报告。所有真实 LLM 调用在测试中用 `MockLLMProvider` 注入。

**Architecture:** 每个 agent 继承 `BaseAgent`,定义 `system_prompt` 与 `run()`。Coder 内部用 `SandboxPipeline` 做自检闭环(失败把错误回灌 LLM 重写,≤2 次)。Analyst 用确定性指标 + 样本内外比较判断过拟合与达标。Reporter 汇总迭代历史生成 Markdown 报告。

**Tech Stack:** Python 3.11+、pydantic v2、Plan 1 的 models/engine、Plan 2 的 BaseAgent/SandboxPipeline/MockLLMProvider。

---

## 范围说明

本计划是 5 计划系列的**第 3 个**。依赖 Plan 1(数据模型/回测引擎)、Plan 2(LLM 抽象/沙箱)。本计划**不涉及**编排器(Orchestrator,在 Plan 4)、CLI(Plan 5)。

## File Structure

```
src/stockbacktest/
├── agents/                      # 已存在(__init__.py + base.py)
│   ├── planner.py                # 新增
│   ├── coder.py                  # 新增(含沙箱自检)
│   ├── analyst.py                # 新增
│   └── reporter.py               # 新增
├── prompts/                      # 新增目录
│   ├── __init__.py
│   ├── planner_v1.md
│   ├── coder_v1.md
│   ├── analyst_v1.md
│   └── reporter_v1.md
└── models/
    └── diagnosis.py              # 新增(Diagnosis / Issue)
tests/
└── unit/
    ├── test_agent_planner.py
    ├── test_agent_coder.py
    ├── test_agent_analyst.py
    └── test_agent_reporter.py
```

**文件职责边界**:
- `agents/planner.py`:自然语言 → `StrategySpec`。纯文本输入,结构化输出。
- `agents/coder.py`:`StrategySpec` → 可执行 `StrategyCode`。内部用 `SandboxPipeline` 自检闭环。
- `agents/analyst.py`:`BacktestResult` → `Diagnosis`。基于指标 + 样本内外比较。
- `agents/reporter.py`:汇总 → Markdown 报告字符串。
- `prompts/*.md`:版本化系统提示词,文件读取,便于 git diff。
- `models/diagnosis.py`:`Diagnosis` 与 `Issue` 数据契约(设计第 2 节)。

---

## Task 1: Diagnosis 数据模型

**Files:**
- Create: `src/stockbacktest/models/diagnosis.py`
- Test: `tests/unit/test_models_diagnosis.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_models_diagnosis.py`:
```python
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_models_diagnosis.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/models/diagnosis.py`:
```python
"""策略诊断数据契约:Analyst 产出。"""
from typing import Literal

from pydantic import BaseModel, field_validator


class Issue(BaseModel):
    """策略缺陷。"""
    type: Literal["risk", "signal", "execution", "overfitting", "cost", "other"]
    description: str
    evidence: str = ""


class Diagnosis(BaseModel):
    """Analyst 对回测结果的诊断。"""
    metrics_summary: str
    identified_issues: list[Issue] = []
    suggested_changes: list[str] = []
    meets_criteria: bool
    overfitting_risk: float                  # 0-1
    next_action: Literal["iterate", "accept", "abort"]

    @field_validator("overfitting_risk")
    @classmethod
    def _risk_range(cls, v: float) -> float:
        if not (0 <= v <= 1):
            raise ValueError("overfitting_risk 必须在 [0, 1]")
        return v
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_models_diagnosis.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/models/diagnosis.py tests/unit/test_models_diagnosis.py
git commit -m "feat(models): add Diagnosis and Issue data contracts"
```

---

## Task 2: prompts 目录与版本化提示词

**Files:**
- Create: `src/stockbacktest/prompts/__init__.py`
- Create: `src/stockbacktest/prompts/planner_v1.md`
- Create: `src/stockbacktest/prompts/coder_v1.md`
- Create: `src/stockbacktest/prompts/analyst_v1.md`
- Create: `src/stockbacktest/prompts/reporter_v1.md`
- Test: `tests/unit/test_prompts_loaded.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_prompts_loaded.py`:
```python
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_prompts_loaded.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/prompts/__init__.py`:
```python
"""版本化的 agent 系统提示词。文件读取,便于 git diff 与非程序员调整。"""
from pathlib import Path

_PROMPTS_DIR = Path(__file__).parent


def load_prompt(name: str) -> str:
    """加载提示词文件(name 不含 .md 后缀)。"""
    path = _PROMPTS_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"Prompt not found: {path}")
    return path.read_text(encoding="utf-8")
```

`src/stockbacktest/prompts/planner_v1.md`:
```markdown
You are a quantitative strategy analyst. Your job is to translate a natural-language
strategy description into a structured StrategySpec.

Rules:
- Output STRICT JSON conforming to StrategySpec schema.
- If the description is ambiguous, fill reasonable defaults and list them in `assumptions`.
- Never fabricate ticker symbols. If unsure about universe, use index_constituent type.
- entry_signals and exit_signals must each have at least one Signal.
- rebalance_freq is one of: daily, weekly, monthly.

StrategySpec schema:
{
  "universe_rule": {"type": "index_constituent"|"explicit", "index": str?, "symbols": [str]?},
  "entry_signals": [{"name": str, "params": {}}],
  "exit_signals": [{"name": str, "params": {}}],
  "position_sizing": {"type": "equal_weight"|"market_cap_weighted"|"fixed_pct", "max_positions": int},
  "risk_controls": [{"type": "stop_loss"|"take_profit"|"max_position_pct", "pct": float}],
  "rebalance_freq": "daily"|"weekly"|"monthly",
  "assumptions": [str]
}
```

`src/stockbacktest/prompts/coder_v1.md`:
```markdown
You are a quantitative developer. Translate a StrategySpec into executable Python code.

Rules:
- The code MUST define a class inheriting `stockbacktest.Strategy`.
- Allowed imports: numpy, pandas, stockbacktest, math, statistics, datetime, typing.
- FORBIDDEN: os, subprocess, socket, open, exec, eval, compile, __import__.
- Implement `on_bar(self, ctx: BarContext) -> list[OrderIntent]`.
- ctx.bar gives current OHLCV; ctx.history gives pandas DataFrame up to current bar.
- ctx.portfolio.market_value() gives total portfolio value.
- Return a JSON object: {"code": "<python source>", "class_name": "<ClassName>"}.

Example skeleton:
```python
import numpy as np
from stockbacktest import Strategy, BarContext, OrderIntent

class MyStrategy(Strategy):
    def on_bar(self, ctx: BarContext):
        if len(ctx.history) < 20:
            return []
        ma20 = ctx.history["close"].rolling(20).mean().iloc[-1]
        if ctx.bar.close > ma20:
            return [OrderIntent(symbol=ctx.bar.symbol, direction="buy", target_pct=0.3)]
        return []
```
```

`src/stockbacktest/prompts/analyst_v1.md`:
```markdown
You are a quantitative performance analyst. Given BacktestResult metrics, produce a Diagnosis.

Decision rules:
- If in-sample performance is good but out-of-sample is poor -> overfitting_risk high, suggest simplifying.
- If max_drawdown < -0.30 -> issue type "risk", suggest adding stop_loss.
- If sharpe_ratio < 0.5 -> issue type "signal", suggest adjusting parameters.
- If turnover > 5.0 -> issue type "cost", suggest lowering rebalance frequency.
- meets_criteria = (sharpe > 1.0 AND max_drawdown > -0.20 AND out_of_sample alpha > 0).
- next_action: "accept" if meets_criteria; "iterate" if not and improvements exist; "abort" on fatal errors.

Output JSON conforming to Diagnosis:
{
  "metrics_summary": str,
  "identified_issues": [{"type": "risk"|"signal"|"execution"|"overfitting"|"cost"|"other", "description": str, "evidence": str}],
  "suggested_changes": [str],
  "meets_criteria": bool,
  "overfitting_risk": float (0-1),
  "next_action": "iterate"|"accept"|"abort"
}
```

`src/stockbacktest/prompts/reporter_v1.md`:
```markdown
You are a report writer. Produce a concise Markdown report from backtest results and diagnosis.

Sections:
1. Executive Summary (3-5 sentences)
2. Strategy Specification (render from StrategySpec)
3. Performance Metrics Table
4. Diagnosis Summary
5. Risk Warnings

Be factual. Use the metrics provided; do not invent numbers.
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_prompts_loaded.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/prompts/ tests/unit/test_prompts_loaded.py
git commit -m "feat(prompts): add versioned system prompts for 4 agents"
```

---

## Task 3: Planner Agent

**Files:**
- Create: `src/stockbacktest/agents/planner.py`
- Test: `tests/unit/test_agent_planner.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_agent_planner.py`:
```python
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_agent_planner.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/agents/planner.py`:
```python
"""Planner agent: 自然语言策略描述 → StrategySpec。"""
from stockbacktest.agents.base import BaseAgent
from stockbacktest.models.strategy import StrategySpec
from stockbacktest.prompts import load_prompt


class Planner(BaseAgent):
    """把用户自然语言策略描述翻译成结构化 StrategySpec。"""

    name = "planner"
    system_prompt = load_prompt("planner_v1")

    def run(self, strategy_text: str) -> StrategySpec:
        """返回解析后的 StrategySpec。"""
        result = self._call(
            input_text=strategy_text,
            output_schema=StrategySpec,
        )
        return result  # type: ignore[return-value]
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_agent_planner.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/agents/planner.py tests/unit/test_agent_planner.py
git commit -m "feat(agents): add Planner agent"
```

---

## Task 4: StrategyCode 模型与 Coder Agent

**Files:**
- Create: `src/stockbacktest/models/strategy_code.py`
- Create: `src/stockbacktest/agents/coder.py`
- Test: `tests/unit/test_agent_coder.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_agent_coder.py`:
```python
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_agent_coder.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现 StrategyCode 模型**

`src/stockbacktest/models/strategy_code.py`:
```python
"""策略代码数据契约:Coder 产出。"""
from typing import Literal

from pydantic import BaseModel


class StrategyCode(BaseModel):
    """Coder 产出的可执行策略代码。"""
    code: str
    class_name: str
    dependencies: list[str] = []
    validation_status: Literal["pending", "passed", "failed"]
    validation_errors: list[str] = []
```

- [ ] **Step 4: 实现 Coder Agent**

`src/stockbacktest/agents/coder.py`:
```python
"""Strategy Coder agent: StrategySpec → 可执行 StrategyCode(沙箱自检闭环)。"""
import json
from datetime import date
from pathlib import Path

from stockbacktest.agents.base import BaseAgent
from stockbacktest.models.diagnosis import Diagnosis
from stockbacktest.models.strategy import StrategySpec
from stockbacktest.models.strategy_code import StrategyCode
from stockbacktest.prompts import load_prompt
from stockbacktest.sandbox import SandboxPipeline


class Coder(BaseAgent):
    """把 StrategySpec 翻译成 Python 策略类。

    自检闭环:生成代码 → 沙箱校验(AST+DryRun)→ 失败把错误回灌 LLM 重写。
    """

    name = "coder"
    system_prompt = load_prompt("coder_v1")

    def __init__(self, provider, model: str, data_cache_dir: Path,
                 max_sandbox_retries: int = 2):
        super().__init__(provider=provider, model=model)
        self.sandbox = SandboxPipeline(data_cache_dir=data_cache_dir)
        self.max_sandbox_retries = max_sandbox_retries

    def run(self, spec: StrategySpec, symbols: list[str],
            start: date, end: date,
            prev_diagnosis: Diagnosis | None = None) -> StrategyCode:
        """生成并通过沙箱校验的策略代码。"""
        input_text = self._render_input(spec, prev_diagnosis)

        last_code: StrategyCode | None = None
        last_errors: list[str] = []
        for attempt in range(self.max_sandbox_retries + 1):
            # 1. 调 LLM 生成代码
            result = self._call(input_text=input_text, output_schema=StrategyCode)
            code: StrategyCode = result  # type: ignore[assignment]

            # 2. 沙箱校验
            sb_result = self.sandbox.check(
                code=code.code, class_name=code.class_name,
                symbols=symbols, start=start, end=end,
            )
            if sb_result.passed:
                return code.model_copy(update={
                    "validation_status": "passed",
                    "validation_errors": [],
                })

            # 3. 失败 → 把错误反馈给 LLM 重写
            last_code = code
            last_errors = []
            if not sb_result.ast_passed:
                last_errors.extend(sb_result.ast_errors)
            if sb_result.dryrun_error:
                last_errors.append(f"DryRun: {sb_result.dryrun_error}")
            input_text = self._render_input(spec, prev_diagnosis, last_errors)

        # 重试耗尽,返回 failed
        return last_code.model_copy(update={
            "validation_status": "failed",
            "validation_errors": last_errors,
        }) if last_code else StrategyCode(
            code="", class_name="", dependencies=[],
            validation_status="failed",
            validation_errors=["No code generated"],
        )

    def _render_input(self, spec: StrategySpec,
                      prev_diagnosis: Diagnosis | None = None,
                      errors: list[str] | None = None) -> str:
        parts = [f"StrategySpec:\n{spec.model_dump_json(indent=2)}"]
        if prev_diagnosis is not None:
            parts.append(f"\nPrevious diagnosis (apply suggested changes):\n"
                         f"{prev_diagnosis.model_dump_json(indent=2)}")
        if errors:
            parts.append(f"\nPrevious attempt failed with errors:\n" +
                         "\n".join(f"- {e}" for e in errors) +
                         "\nPlease fix and regenerate.")
        return "\n".join(parts)
```

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest tests/unit/test_agent_coder.py -v`
Expected: 5 passed

- [ ] **Step 6: Commit**

```bash
git add src/stockbacktest/models/strategy_code.py src/stockbacktest/agents/coder.py tests/unit/test_agent_coder.py
git commit -m "feat(agents): add Coder agent with sandbox self-check loop"
```

---

## Task 5: Analyst Agent

**Files:**
- Create: `src/stockbacktest/agents/analyst.py`
- Test: `tests/unit/test_agent_analyst.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_agent_analyst.py`:
```python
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_agent_analyst.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/agents/analyst.py`:
```python
"""Analyst agent: BacktestResult → Diagnosis(指标解读+缺陷+改进建议)。"""
from stockbacktest.agents.base import BaseAgent
from stockbacktest.models.diagnosis import Diagnosis
from stockbacktest.models.result import BacktestResult
from stockbacktest.models.strategy import StrategySpec
from stockbacktest.prompts import load_prompt


class Analyst(BaseAgent):
    """解读绩效指标,定位缺陷,给出可执行改进建议。"""

    name = "analyst"
    system_prompt = load_prompt("analyst_v1")

    def run(self, result: BacktestResult, spec: StrategySpec,
            out_of_sample_result: BacktestResult | None = None) -> Diagnosis:
        """返回 Diagnosis。若提供样本外结果,一并比较。"""
        input_text = self._render_input(result, spec, out_of_sample_result)
        d = self._call(input_text=input_text, output_schema=Diagnosis)
        return d  # type: ignore[return-value]

    def _render_input(self, result: BacktestResult, spec: StrategySpec,
                      out_of_sample: BacktestResult | None) -> str:
        parts = [
            f"StrategySpec:\n{spec.model_dump_json(indent=2)}",
            f"\nIn-sample BacktestResult metrics:\n{result.metrics.model_dump_json(indent=2)}",
        ]
        if out_of_sample is not None:
            parts.append(
                f"\nOut-of-sample BacktestResult metrics:\n"
                f"{out_of_sample.metrics.model_dump_json(indent=2)}"
            )
        return "\n".join(parts)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_agent_analyst.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/agents/analyst.py tests/unit/test_agent_analyst.py
git commit -m "feat(agents): add Analyst agent with out-of-sample comparison"
```

---

## Task 6: Reporter Agent

**Files:**
- Create: `src/stockbacktest/agents/reporter.py`
- Test: `tests/unit/test_agent_reporter.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_agent_reporter.py`:
```python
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_agent_reporter.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/agents/reporter.py`:
```python
"""Reporter agent: 汇总 BacktestResult + Diagnosis + 迭代历史 → Markdown 报告。"""
import json

from stockbacktest.agents.base import BaseAgent
from stockbacktest.models.diagnosis import Diagnosis
from stockbacktest.models.result import BacktestResult
from stockbacktest.models.strategy import StrategySpec
from stockbacktest.prompts import load_prompt


class Reporter(BaseAgent):
    """生成人类可读的 Markdown 回测报告。"""

    name = "reporter"
    system_prompt = load_prompt("reporter_v1")

    def run(self, result: BacktestResult, diagnosis: Diagnosis,
            spec: StrategySpec,
            iteration_history: list[dict]) -> str:
        """返回 Markdown 报告字符串。"""
        input_text = self._render_input(result, diagnosis, spec, iteration_history)
        # Reporter 返回纯文本(Markdown),不用结构化输出
        report = self._call(input_text=input_text, output_schema=None)
        return report  # type: ignore[return-value]

    def _render_input(self, result: BacktestResult, diagnosis: Diagnosis,
                     spec: StrategySpec,
                     iteration_history: list[dict]) -> str:
        parts = [
            f"StrategySpec:\n{spec.model_dump_json(indent=2)}",
            f"\nFinal BacktestResult metrics:\n{result.metrics.model_dump_json(indent=2)}",
            f"\nDiagnosis:\n{diagnosis.model_dump_json(indent=2)}",
            f"\nIteration history:\n{json.dumps(iteration_history, indent=2, default=str)}",
        ]
        return "\n".join(parts)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_agent_reporter.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/agents/reporter.py tests/unit/test_agent_reporter.py
git commit -m "feat(agents): add Reporter agent"
```

---

## Task 7: API 导出与全量回归

**Files:**
- Modify: `src/stockbacktest/__init__.py`
- Modify: `src/stockbacktest/agents/__init__.py`
- Test: 全量回归

- [ ] **Step 1: 更新 `agents/__init__.py` 导出 4 个 agent**

读取 `/workspace/src/stockbacktest/agents/__init__.py`(当前为空),写入:

```python
"""LLM agents: Planner / Coder / Analyst / Reporter。"""
from stockbacktest.agents.analyst import Analyst
from stockbacktest.agents.base import BaseAgent
from stockbacktest.agents.coder import Coder
from stockbacktest.agents.planner import Planner
from stockbacktest.agents.reporter import Reporter

__all__ = ["BaseAgent", "Planner", "Coder", "Analyst", "Reporter"]
```

- [ ] **Step 2: 更新 `src/stockbacktest/__init__.py` 导出 Plan 3 符号**

读取 `/workspace/src/stockbacktest/__init__.py`,在现有导出基础上追加 Plan 3 的公开符号。在 `# Agents (Plan 2)` 段下追加:

```python
# Agents (Plan 3)
from stockbacktest.agents.analyst import Analyst
from stockbacktest.agents.coder import Coder
from stockbacktest.agents.planner import Planner
from stockbacktest.agents.reporter import Reporter

# Models (Plan 3)
from stockbacktest.models.diagnosis import Diagnosis, Issue
from stockbacktest.models.strategy_code import StrategyCode
```

并在 `__all__` 列表末尾(右括号前)追加:
```python
    # Plan 3 - Agents
    "Planner", "Coder", "Analyst", "Reporter",
    # Plan 3 - Models
    "Diagnosis", "Issue", "StrategyCode",
```

- [ ] **Step 3: 运行全量测试**

Run: `pytest -v`
Expected: 所有测试通过(Plan 1+2 的 124 + Plan 3 新增约 30 = 约 154 个)。

- [ ] **Step 4: 运行 lint**

Run: `ruff check src tests`
Expected: 无错误。

- [ ] **Step 5: 验证 import**

Run:
```bash
python -c "from stockbacktest import Planner, Coder, Analyst, Reporter, Diagnosis, StrategyCode; print('OK')"
```
Expected: 输出 `OK`

- [ ] **Step 6: Commit**

```bash
git add src/stockbacktest/__init__.py src/stockbacktest/agents/__init__.py
git commit -m "feat: export Plan 3 agents and models in public API"
```

---

## 完成标准

本计划完成后,系统具备:

1. ✅ **Planner**:自然语言 → `StrategySpec`(结构化输出 + JSON 重试)
2. ✅ **Coder**:`StrategySpec` → `StrategyCode`,内部 `SandboxPipeline` 自检闭环(≤2 次重写)
3. ✅ **Analyst**:`BacktestResult` → `Diagnosis`,支持样本内外比较判断过拟合
4. ✅ **Reporter**:汇总 → Markdown 报告字符串
5. ✅ 版本化 prompts(`prompts/*.md`),便于 git diff
6. ✅ `Diagnosis` / `Issue` / `StrategyCode` 数据契约
7. ✅ 全量测试覆盖,无真实 LLM 调用(全 mock)

**用户可立即**:用 `MockLLMProvider` 测试单个 agent;Planner/Coder/Analyst/Reporter 可独立调用。

**后续计划**:
- Plan 4: 编排器(Orchestrator)+ 持久化(RunStore)+ 重放(Replay)
- Plan 5: CLI + 报告 + 配置

---

## 自审笔记

**Spec coverage(对照设计第 4 节)**:
- Planner(natural language → StrategySpec)→ Task 3
- Strategy Coder(StrategySpec → StrategyCode,沙箱自检)→ Task 4(含 SandboxPipeline 闭环)
- Analyst(BacktestResult → Diagnosis,样本内外比较)→ Task 5
- Reporter(汇总 → Markdown 报告)→ Task 6
- Prompt 版本化 → Task 2(prompts/*.md + load_prompt)
- 结构化输出优先(4 agent 均要求 Pydantic 模型)→ Task 3/4/5 用 output_schema;Task 6 返回字符串(Markdown)
- Coder 自检闭环(沙箱 DryRun 错误回灌 LLM)→ Task 4 `max_sandbox_retries` + `_render_input` 带 errors
- Analyst 不过度自主(决策逻辑在系统提示约束)→ Task 2 analyst_v1.md 含决策规则
- 全链路可重放 → Plan 4(编排器记录所有 LLM 调用)

**Placeholder scan**:无 TODO/TBD,所有步骤含完整代码。

**Type consistency**:
- `Planner.run(strategy_text: str) -> StrategySpec` — Task 3 定义,Plan 4 将调用
- `Coder.run(spec, symbols, start, end, prev_diagnosis=None) -> StrategyCode` — Task 4 定义,Plan 4 将调用
- `Analyst.run(result, spec, out_of_sample_result=None) -> Diagnosis` — Task 5 定义,Plan 4 将调用
- `Reporter.run(result, diagnosis, spec, iteration_history) -> str` — Task 6 定义,Plan 4 将调用
- `StrategyCode` 字段(code, class_name, dependencies, validation_status, validation_errors)在 Task 4 定义,与设计第 2 节一致
- `Diagnosis` 字段(metrics_summary, identified_issues, suggested_changes, meets_criteria, overfitting_risk, next_action)在 Task 1 定义,与设计第 2 节一致
- `SandboxPipeline.check(code, class_name, symbols, start, end)` — Plan 2 已定义,Task 4 Coder 调用一致
- `BaseAgent._call(input_text, output_schema, temperature)` — Plan 2 已定义,Task 3/4/5/6 调用一致

**Ambiguity check**:
- Coder 的 `max_sandbox_retries=2` 含义:总共最多 3 次尝试(初始 + 2 次重写),与 Analyst 的 `max_iterations` 解耦
- Reporter 不用结构化输出(Markdown 是自由文本),`output_schema=None` 返回字符串
- Analyst 的样本内外比较:仅当 `out_of_sample_result` 提供时才在 prompt 中包含,否则只看样本内
- Task 4 测试 `test_coder_marks_failed_after_max_retries` 用 3 个 bad 响应(初始 + 2 次重写),匹配 `max_sandbox_retries=2`
