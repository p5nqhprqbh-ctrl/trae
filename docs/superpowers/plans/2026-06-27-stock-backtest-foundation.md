# 股票回测系统 - 基础(数据模型 + 回测引擎)实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一个确定性的、事件驱动的股票回测引擎,用户可继承 `Strategy` 基类手写策略并跑出含净值曲线、绩效指标的完整回测结果。

**Architecture:** 事件驱动回测。DataFeed 按 bar 推送行情 → Strategy.on_bar 产生 OrderIntent → RiskMgr 风控闸门 → Broker 提交订单 → Matcher 次日开盘撮合 → Portfolio 更新持仓 → MetricsCalc 累计净值与指标。所有指标确定性计算,无 LLM 介入。仅做多/现货/日线,匹配 A 股规则(T+1、印花税、涨跌停)。

**Tech Stack:** Python 3.11+、pandas、numpy、pydantic v2、akshare(数据)、pyarrow(Parquet 缓存)、pytest、ruff、mypy。

---

## 范围说明

本计划是 5 计划系列的**第 1 个(基础)**。后续计划(LLM 抽象 + 沙箱、Agents、编排 + 持久化、CLI + 报告)依赖此处的 models 与 engine 模块。本计划**不涉及**任何 LLM 调用。

## File Structure

```
stockbacktest/
├── pyproject.toml
├── README.md
├── src/stockbacktest/
│   ├── __init__.py                  # 公开 API
│   ├── models/
│   │   ├── __init__.py
│   │   ├── config.py                # BacktestConfig
│   │   ├── strategy.py              # StrategySpec, UniverseRule, Signal, PositionSizing, RiskControl
│   │   ├── engine.py                # Bar, OrderIntent, Fill, Position
│   │   └── result.py                 # BacktestResult, Trade, PerformanceMetrics, Holding
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── strategy.py               # Strategy 基类、BarContext、SessionContext
│   │   ├── portfolio.py              # Portfolio(账户/持仓)
│   │   ├── matcher.py                # 撮合器
│   │   ├── riskmgr.py                # 风控闸门
│   │   ├── broker.py                 # 订单管理 + T+1 冻结
│   │   ├── metrics.py                # MetricsCalc(确定性)
│   │   ├── datafeed.py               # akshare 适配 + Parquet 缓存
│   │   └── backtester.py             # 引擎主类
│   └── utils/
│       ├── __init__.py
│       └── calendar.py               # 交易日历
├── tests/
│   ├── conftest.py                   # 共享 fixture(sample_bars, simple_strategy)
│   ├── fixtures/
│   │   └── sample_bars.csv           # 固定测试数据(10 标的 × 100 交易日)
│   ├── unit/
│   │   ├── test_models_config.py
│   │   ├── test_models_strategy.py
│   │   ├── test_models_engine.py
│   │   ├── test_portfolio.py
│   │   ├── test_matcher.py
│   │   ├── test_riskmgr.py
│   │   ├── test_broker.py
│   │   ├── test_metrics.py
│   │   └── test_calendar.py
│   └── integration/
│       └── test_backtester.py        # 引擎端到端
```

**文件职责边界**:
- `models/`:纯数据契约(Pydantic),无业务逻辑,可被任何层 import。
- `engine/strategy.py`:`Strategy` 基类与执行上下文,用户继承点。
- `engine/portfolio.py`:账户状态机(现金/持仓),纯逻辑。
- `engine/matcher.py`:单 bar 内的撮合规则,纯函数式,易测。
- `engine/riskmgr.py`:订单闸门,纯函数式。
- `engine/broker.py`:跨 bar 订单生命周期(T+1 冻结、pending→filled)。
- `engine/metrics.py`:净值/指标计算,纯函数,可单独喂序列测试。
- `engine/datafeed.py`:akshare 适配与缓存,唯一外部依赖点。
- `engine/backtester.py`:编排上述组件,产生 `BacktestResult`。

---

## Task 1: 项目脚手架与依赖

**Files:**
- Create: `pyproject.toml`
- Create: `src/stockbacktest/__init__.py`
- Create: `README.md`
- Create: `tests/__init__.py`

- [ ] **Step 1: 创建 `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "stockbacktest"
version = "0.1.0"
description = "LLM-agent-driven stock backtesting system"
requires-python = ">=3.11"
dependencies = [
    "akshare>=1.12",
    "pandas>=2.0",
    "numpy>=1.24",
    "pydantic>=2.5",
    "pyarrow>=15.0",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "pytest-cov", "ruff>=0.4", "mypy>=1.10"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-v"
markers = [
    "network: tests requiring network access (deselect with -m 'not network')",
]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.mypy]
python_version = "3.11"
strict = true
```

- [ ] **Step 2: 创建空 `__init__.py` 与 README**

`src/stockbacktest/__init__.py`:
```python
"""stockbacktest: stock backtesting with LLM agents."""
__version__ = "0.1.0"
```

`README.md`:
```markdown
# stockbacktest

LLM-agent-driven stock backtesting system. Foundation plan implements the
deterministic event-driven backtest engine.
```

`tests/__init__.py`:
```python
```

- [ ] **Step 3: 安装并验证环境**

Run: `pip install -e ".[dev]"`
Expected: 安装成功,无报错。

Run: `python -c "import stockbacktest; print(stockbacktest.__version__)"`
Expected: 输出 `0.1.0`

- [ ] **Step 4: 验证 pytest 可运行**

Run: `pytest -q`
Expected: `no tests ran`(0 错误),退出码 0。

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/stockbacktest/__init__.py README.md tests/__init__.py
git commit -m "chore: scaffold stockbacktest project structure"
```

---

## Task 2: 交易日历工具

**Files:**
- Create: `src/stockbacktest/utils/calendar.py`
- Create: `src/stockbacktest/utils/__init__.py`
- Test: `tests/unit/test_calendar.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_calendar.py`:
```python
from datetime import date
from stockbacktest.utils.calendar import is_trading_day, trading_days_between


def test_is_trading_day_returns_true_for_weekday():
    assert is_trading_day(date(2024, 1, 15)) is True  # 周一


def test_is_trading_day_returns_false_for_weekend():
    assert is_trading_day(date(2024, 1, 13)) is False  # 周六
    assert is_trading_day(date(2024, 1, 14)) is False  # 周日


def test_is_trading_day_returns_false_for_holiday():
    # 2024-01-01 元旦
    assert is_trading_day(date(2024, 1, 1)) is False


def test_trading_days_between_excludes_weekends_and_holidays():
    days = trading_days_between(date(2024, 1, 1), date(2024, 1, 8))
    # 排除 1/1(元旦)、1/6(周六)、1/7(周日)
    assert days == [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4),
                    date(2024, 1, 5), date(2024, 1, 8)]
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_calendar.py -v`
Expected: FAIL with `ModuleNotFoundError: stockbacktest.utils.calendar`

- [ ] **Step 3: 实现**

`src/stockbacktest/utils/__init__.py`:
```python
```

`src/stockbacktest/utils/calendar.py`:
```python
"""交易日历:周末 + 固定节假日过滤。节假日表为本期简化版(2024 年)。"""
from datetime import date, timedelta

# 2024 年 A 股主要节假日(简化版;完整版本可后续接入 akshare 交易日历)
_HOLIDAYS_2024 = {
    date(2024, 1, 1),                          # 元旦
    date(2024, 2, 9), date(2024, 2, 12), date(2024, 2, 13),
    date(2024, 2, 14), date(2024, 2, 15), date(2024, 2, 16),  # 春节
    date(2024, 4, 4), date(2024, 4, 5),        # 清明
    date(2024, 5, 1), date(2024, 5, 2), date(2024, 5, 3),  # 劳动节
    date(2024, 6, 10),                          # 端午
    date(2024, 9, 16), date(2024, 9, 17),       # 中秋
    date(2024, 10, 1), date(2024, 10, 2), date(2024, 10, 3),
    date(2024, 10, 4), date(2024, 10, 7),       # 国庆
}


def is_trading_day(d: date) -> bool:
    """True 若 d 为交易日(工作日且非节假日)。"""
    if d.weekday() >= 5:  # 5=周六, 6=周日
        return False
    return d not in _HOLIDAYS_2024


def trading_days_between(start: date, end: date) -> list[date]:
    """返回 [start, end] 闭区间内所有交易日,升序。"""
    out: list[date] = []
    cur = start
    while cur <= end:
        if is_trading_day(cur):
            out.append(cur)
        cur += timedelta(days=1)
    return out
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_calendar.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/utils/ tests/unit/test_calendar.py
git commit -m "feat(utils): add trading calendar with 2024 holidays"
```

---

## Task 3: 回测配置模型

**Files:**
- Create: `src/stockbacktest/models/__init__.py`
- Create: `src/stockbacktest/models/config.py`
- Test: `tests/unit/test_models_config.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_models_config.py`:
```python
from datetime import date
import pytest
from pydantic import ValidationError
from stockbacktest.models.config import BacktestConfig


def test_backtest_config_defaults():
    cfg = BacktestConfig(
        universe=["000001.SZ"],
        start_date=date(2024, 1, 2),
        end_date=date(2024, 6, 28),
    )
    assert cfg.initial_capital == 1_000_000
    assert cfg.commission_rate == 0.0003
    assert cfg.stamp_tax_rate == 0.001
    assert cfg.slippage_bps == 5.0
    assert cfg.benchmark == "000300.SH"
    assert cfg.out_of_sample_start is None


def test_backtest_config_rejects_empty_universe():
    with pytest.raises(ValidationError):
        BacktestConfig(
            universe=[],
            start_date=date(2024, 1, 2),
            end_date=date(2024, 6, 28),
        )


def test_backtest_config_rejects_negative_capital():
    with pytest.raises(ValidationError):
        BacktestConfig(
            universe=["000001.SZ"],
            start_date=date(2024, 1, 2),
            end_date=date(2024, 6, 28),
            initial_capital=-100,
        )


def test_backtest_config_rejects_end_before_start():
    with pytest.raises(ValidationError):
        BacktestConfig(
            universe=["000001.SZ"],
            start_date=date(2024, 6, 28),
            end_date=date(2024, 1, 2),
        )
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_models_config.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/models/__init__.py`:
```python
```

`src/stockbacktest/models/config.py`:
```python
"""回测配置数据契约。"""
from datetime import date

from pydantic import BaseModel, field_validator, model_validator


class BacktestConfig(BaseModel):
    """单次回测的确定性配置。"""
    universe: list[str]
    start_date: date
    end_date: date
    initial_capital: float = 1_000_000.0
    commission_rate: float = 0.0003      # 双向佣金费率
    stamp_tax_rate: float = 0.001        # 印花税(仅卖出)
    slippage_bps: float = 5.0            # 滑点(bps)
    benchmark: str = "000300.SH"
    out_of_sample_start: date | None = None  # 样本外起始日(过拟合防护)

    @field_validator("universe")
    @classmethod
    def _universe_nonempty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("universe 不能为空")
        return v

    @field_validator("initial_capital")
    @classmethod
    def _capital_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("initial_capital 必须为正")
        return v

    @model_validator(mode="after")
    def _check_dates(self) -> "BacktestConfig":
        if self.end_date < self.start_date:
            raise ValueError("end_date 不能早于 start_date")
        return self
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_models_config.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/models/ tests/unit/test_models_config.py
git commit -m "feat(models): add BacktestConfig with validation"
```

---

## Task 4: 引擎数据模型(Bar / OrderIntent / Fill / Position)

**Files:**
- Create: `src/stockbacktest/models/engine.py`
- Test: `tests/unit/test_models_engine.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_models_engine.py`:
```python
from datetime import date, datetime
import pytest
from pydantic import ValidationError
from stockbacktest.models.engine import Bar, OrderIntent, Fill, Position


def test_bar_basic():
    bar = Bar(
        symbol="000001.SZ",
        date=date(2024, 1, 2),
        open=10.0, high=10.5, low=9.8, close=10.2,
        volume=1_000_000,
    )
    assert bar.symbol == "000001.SZ"
    assert bar.close == 10.2


def test_bar_rejects_negative_price():
    with pytest.raises(ValidationError):
        Bar(symbol="X", date=date(2024, 1, 2),
            open=-1, high=1, low=1, close=1, volume=1)


def test_order_intent_market_buy_by_quantity():
    oi = OrderIntent(symbol="000001.SZ", direction="buy", quantity=100)
    assert oi.order_type == "market"
    assert oi.target_pct is None


def test_order_intent_requires_quantity_or_target_pct():
    with pytest.raises(ValidationError):
        OrderIntent(symbol="000001.SZ", direction="buy", quantity=None, target_pct=None)


def test_order_intent_quantity_must_be_positive():
    with pytest.raises(ValidationError):
        OrderIntent(symbol="000001.SZ", direction="buy", quantity=-100)


def test_fill_basic():
    f = Fill(
        symbol="000001.SZ", direction="buy", quantity=100,
        price=10.05, commission=3.015, stamp_tax=0.0,
        timestamp=datetime(2024, 1, 3, 9, 30),
    )
    assert f.stamp_tax == 0.0


def test_fill_rejects_negative_quantity():
    with pytest.raises(ValidationError):
        Fill(symbol="X", direction="buy", quantity=-1, price=10,
             commission=0, stamp_tax=0, timestamp=datetime(2024, 1, 3))


def test_position_avg_cost():
    pos = Position(symbol="000001.SZ", quantity=100, avg_cost=10.0, last_price=10.5)
    assert pos.market_value() == 1050.0


def test_position_zero_quantity_market_value():
    pos = Position(symbol="000001.SZ", quantity=0, avg_cost=0.0, last_price=10.5)
    assert pos.market_value() == 0.0
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_models_engine.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/models/engine.py`:
```python
"""引擎内部数据模型:Bar / OrderIntent / Fill / Position。"""
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, field_validator, model_validator


class Bar(BaseModel):
    """单根 OHLCV K 线。"""
    symbol: str
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: float

    @field_validator("open", "high", "low", "close")
    @classmethod
    def _price_nonneg(cls, v: float) -> float:
        if v < 0:
            raise ValueError("价格不能为负")
        return v


class OrderIntent(BaseModel):
    """策略产生的交易意图。"""
    symbol: str
    direction: Literal["buy", "sell"]
    quantity: int | None = None
    target_pct: float | None = None       # 0-1,目标仓位占总市值比例
    order_type: Literal["market", "limit"] = "market"
    limit_price: float | None = None

    @model_validator(mode="after")
    def _require_qty_or_pct(self) -> "OrderIntent":
        if self.quantity is None and self.target_pct is None:
            raise ValueError("quantity 与 target_pct 必须指定其一")
        return self

    @field_validator("quantity")
    @classmethod
    def _qty_positive(cls, v: int | None) -> int | None:
        if v is not None and v <= 0:
            raise ValueError("quantity 必须为正")
        return v

    @field_validator("target_pct")
    @classmethod
    def _pct_range(cls, v: float | None) -> float | None:
        if v is not None and not (0 <= v <= 1):
            raise ValueError("target_pct 必须在 [0, 1]")
        return v


class Fill(BaseModel):
    """已成交记录。"""
    symbol: str
    direction: Literal["buy", "sell"]
    quantity: int
    price: float
    commission: float
    stamp_tax: float
    timestamp: datetime

    @field_validator("quantity")
    @classmethod
    def _qty_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("quantity 必须为正")
        return v


class Position(BaseModel):
    """单个标的的持仓快照。"""
    symbol: str
    quantity: int
    avg_cost: float
    last_price: float

    def market_value(self) -> float:
        """持仓市值。"""
        return self.quantity * self.last_price
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_models_engine.py -v`
Expected: 9 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/models/engine.py tests/unit/test_models_engine.py
git commit -m "feat(models): add Bar/OrderIntent/Fill/Position"
```

---

## Task 5: 策略规格模型(StrategySpec 及子结构)

**Files:**
- Create: `src/stockbacktest/models/strategy.py`
- Test: `tests/unit/test_models_strategy.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_models_strategy.py`:
```python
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_models_strategy.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/models/strategy.py`:
```python
"""策略规格数据契约:Planner 产出的结构化策略描述。"""
from typing import Literal

from pydantic import BaseModel, field_validator, model_validator


class UniverseRule(BaseModel):
    """标的范围规则。"""
    type: Literal["index_constituent", "explicit"]
    index: str | None = None               # type=index_constituent 时使用
    symbols: list[str] | None = None       # type=explicit 时使用

    @model_validator(mode="after")
    def _check_consistency(self) -> "UniverseRule":
        if self.type == "index_constituent" and not self.index:
            raise ValueError("index_constituent 类型必须提供 index")
        if self.type == "explicit" and not self.symbols:
            raise ValueError("explicit 类型必须提供 symbols")
        return self


class Signal(BaseModel):
    """交易信号定义(参数化)。"""
    name: str
    params: dict = {}


class PositionSizing(BaseModel):
    """仓位规则。"""
    type: Literal["equal_weight", "market_cap_weighted", "fixed_pct"]
    max_positions: int = 10

    @field_validator("max_positions")
    @classmethod
    def _positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("max_positions 必须为正")
        return v


class RiskControl(BaseModel):
    """风控规则。"""
    type: Literal["stop_loss", "take_profit", "max_position_pct"]
    pct: float                              # 0-1

    @field_validator("pct")
    @classmethod
    def _range(cls, v: float) -> float:
        if not (0 <= v <= 1):
            raise ValueError("pct 必须在 [0, 1]")
        return v


class StrategySpec(BaseModel):
    """策略完整规格。Planner 产出,Coder 据此生成代码。"""
    universe_rule: UniverseRule
    entry_signals: list[Signal]
    exit_signals: list[Signal]
    position_sizing: PositionSizing
    risk_controls: list[RiskControl] = []
    rebalance_freq: Literal["daily", "weekly", "monthly"] = "daily"
    assumptions: list[str] = []
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_models_strategy.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/models/strategy.py tests/unit/test_models_strategy.py
git commit -m "feat(models): add StrategySpec and sub-structures"
```

---

## Task 6: 回测结果模型(PerformanceMetrics / Trade / Holding / BacktestResult)

**Files:**
- Create: `src/stockbacktest/models/result.py`
- Test: `tests/unit/test_models_result.py` (新建)

- [ ] **Step 1: 写失败测试**

`tests/unit/test_models_result.py`:
```python
from datetime import date, datetime
import pandas as pd
import pytest
from pydantic import ValidationError
from stockbacktest.models.result import (
    PerformanceMetrics, Trade, Holding, BacktestResult,
)


def test_performance_metrics_basic():
    m = PerformanceMetrics(
        total_return=0.20, annual_return=0.18, sharpe_ratio=1.2,
        max_drawdown=-0.10, win_rate=0.55, profit_factor=1.5,
        turnover=2.3, benchmark_return=0.08, alpha=0.10, beta=0.95,
    )
    assert m.sharpe_ratio == 1.2


def test_trade_basic():
    t = Trade(
        symbol="000001.SZ", direction="buy", quantity=100,
        price=10.0, commission=3.0, stamp_tax=0.0,
        timestamp=datetime(2024, 1, 3, 9, 30),
    )
    assert t.direction == "buy"


def test_holding_snapshot():
    h = Holding(date=date(2024, 1, 3), cash=900_000,
                positions={"000001.SZ": (100, 10.0)})
    assert h.cash == 900_000


def test_backtest_result_with_dataframe():
    eq = pd.DataFrame({"date": [date(2024, 1, 3)], "equity": [1_000_100]})
    res = BacktestResult(
        trades=[], equity_curve=eq, holdings=[],
        metrics=PerformanceMetrics(
            total_return=0, annual_return=0, sharpe_ratio=0,
            max_drawdown=0, win_rate=0, profit_factor=0,
            turnover=0, benchmark_return=0, alpha=0, beta=0,
        ),
        in_sample=True, iteration=1,
    )
    assert res.iteration == 1
    assert len(res.equity_curve) == 1


def test_backtest_result_rejects_negative_iteration():
    eq = pd.DataFrame()
    with pytest.raises(ValidationError):
        BacktestResult(
            trades=[], equity_curve=eq, holdings=[],
            metrics=PerformanceMetrics(
                total_return=0, annual_return=0, sharpe_ratio=0,
                max_drawdown=0, win_rate=0, profit_factor=0,
                turnover=0, benchmark_return=0, alpha=0, beta=0,
            ),
            in_sample=True, iteration=0,
        )
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_models_result.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/models/result.py`:
```python
"""回测结果数据契约。"""
from datetime import date, datetime
from typing import Literal

import pandas as pd
from pydantic import BaseModel, field_validator


class PerformanceMetrics(BaseModel):
    """确定性计算的绩效指标。LLM 不可修改。"""
    total_return: float
    annual_return: float
    sharpe_ratio: float
    max_drawdown: float                  # 负值
    win_rate: float                      # 0-1
    profit_factor: float
    turnover: float
    benchmark_return: float
    alpha: float
    beta: float


class Trade(BaseModel):
    """成交记录(用于报告与指标计算)。"""
    symbol: str
    direction: Literal["buy", "sell"]
    quantity: int
    price: float
    commission: float
    stamp_tax: float
    timestamp: datetime


class Holding(BaseModel):
    """每日持仓快照。"""
    date: date
    cash: float
    positions: dict[str, tuple[int, float]]  # symbol -> (quantity, avg_cost)


class BacktestResult(BaseModel):
    """回测引擎最终产出。"""
    trades: list[Trade]
    equity_curve: pd.DataFrame            # columns: date, equity, (benchmark)
    holdings: list[Holding]
    metrics: PerformanceMetrics
    in_sample: bool
    iteration: int

    # 允许 pandas 类型
    model_config = {"arbitrary_types_allowed": True}

    @field_validator("iteration")
    @classmethod
    def _iter_positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError("iteration 必须 >= 1")
        return v
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_models_result.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/models/result.py tests/unit/test_models_result.py
git commit -m "feat(models): add PerformanceMetrics/Trade/Holding/BacktestResult"
```

---

## Task 7: Strategy 基类与执行上下文

**Files:**
- Create: `src/stockbacktest/engine/__init__.py`
- Create: `src/stockbacktest/engine/strategy.py`
- Test: `tests/unit/test_strategy_base.py` (新建)

- [ ] **Step 1: 写失败测试**

`tests/unit/test_strategy_base.py`:
```python
from datetime import date
import pandas as pd
from stockbacktest.engine.strategy import Strategy, BarContext, SessionContext
from stockbacktest.models.engine import Bar


class StubStrategy(Strategy):
    def __init__(self):
        self.bars_seen = 0
        self.session_started = False
        self.session_ended = False

    def on_session_start(self, ctx: SessionContext) -> None:
        self.session_started = True

    def on_bar(self, ctx: BarContext):
        self.bars_seen += 1
        return []

    def on_session_end(self, ctx: SessionContext) -> None:
        self.session_ended = True


def test_session_context_holds_universe():
    ctx = SessionContext(universe=["000001.SZ"], start_date=date(2024,1,2),
                         end_date=date(2024,6,28))
    assert ctx.universe == ["000001.SZ"]


def test_bar_context_exposes_fields():
    bar = Bar(symbol="000001.SZ", date=date(2024,1,2),
              open=10, high=10.5, low=9.8, close=10.2, volume=1_000_000)
    history = pd.DataFrame({"close": [9.5, 10.0, 10.2]})
    ctx = BarContext(date=date(2024,1,2), bar=bar, history=history,
                     portfolio=None, universe=["000001.SZ"])
    assert ctx.bar.close == 10.2
    assert len(ctx.history) == 3


def test_strategy_lifecycle_callbacks_invoked():
    strat = StubStrategy()
    sess_ctx = SessionContext(universe=["000001.SZ"], start_date=date(2024,1,2),
                             end_date=date(2024,1,2))
    strat.on_session_start(sess_ctx)
    bar = Bar(symbol="000001.SZ", date=date(2024,1,2),
              open=10, high=10, low=10, close=10, volume=1)
    bar_ctx = BarContext(date=date(2024,1,2), bar=bar,
                         history=pd.DataFrame({"close": [10]}),
                         portfolio=None, universe=["000001.SZ"])
    strat.on_bar(bar_ctx)
    strat.on_session_end(sess_ctx)
    assert strat.session_started and strat.session_ended and strat.bars_seen == 1
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_strategy_base.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/engine/__init__.py`:
```python
```

`src/stockbacktest/engine/strategy.py`:
```python
"""策略基类与执行上下文。用户继承 Strategy 实现 on_bar。"""
from abc import ABC, abstractmethod
from datetime import date

import pandas as pd

from stockbacktest.models.engine import Bar, OrderIntent


class SessionContext:
    """回测会话上下文(会话开始/结束传入)。"""
    def __init__(self, universe: list[str], start_date: date, end_date: date):
        self.universe = universe
        self.start_date = start_date
        self.end_date = end_date


class BarContext:
    """每个 bar 的上下文(传入 on_bar)。"""
    def __init__(self, date_: date, bar: Bar, history: pd.DataFrame,
                 portfolio, universe: list[str]):
        self.date = date_
        self.bar = bar
        self.history = history           # 截至当前 bar 的历史行情(含当前)
        self.portfolio = portfolio       # 只读 PortfolioView(可为 None 于测试)
        self.universe = universe


class Strategy(ABC):
    """用户策略基类。Coder 产出的代码必须继承此类。"""

    def on_session_start(self, ctx: SessionContext) -> None:
        """回测开始前调用,可做初始化。默认空实现。"""

    @abstractmethod
    def on_bar(self, ctx: BarContext) -> list[OrderIntent]:
        """每个 bar 调用,返回交易意图列表。"""

    def on_session_end(self, ctx: SessionContext) -> None:
        """回测结束后调用。默认空实现。"""
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_strategy_base.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/engine/__init__.py src/stockbacktest/engine/strategy.py tests/unit/test_strategy_base.py
git commit -m "feat(engine): add Strategy base class and contexts"
```

---

## Task 8: Portfolio(账户/持仓状态机)

**Files:**
- Create: `src/stockbacktest/engine/portfolio.py`
- Test: `tests/unit/test_portfolio.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_portfolio.py`:
```python
from datetime import date
import pytest
from stockbacktest.engine.portfolio import Portfolio
from stockbacktest.models.engine import Fill


def _buy_fill(symbol="000001.SZ", qty=100, price=10.0, commission=3.0):
    return Fill(symbol=symbol, direction="buy", quantity=qty, price=price,
                commission=commission, stamp_tax=0.0,
                timestamp=__import__("datetime").datetime(2024,1,3,9,30))


def _sell_fill(symbol="000001.SZ", qty=100, price=11.0, commission=3.3):
    return Fill(symbol=symbol, direction="sell", quantity=qty, price=price,
                commission=commission, stamp_tax=11.0 * 100 * 0.001,
                timestamp=__import__("datetime").datetime(2024,1,4,9,30))


def test_initial_portfolio():
    p = Portfolio(cash=1_000_000.0)
    assert p.cash == 1_000_000.0
    assert p.market_value() == 1_000_000.0


def test_buy_decreases_cash_and_creates_position():
    p = Portfolio(cash=1_000_000.0)
    p.apply(_buy_fill(qty=100, price=10.0, commission=3.0))
    assert p.cash == pytest.approx(1_000_000 - 1000 - 3.0)
    assert p.positions["000001.SZ"].quantity == 100
    assert p.positions["000001.SZ"].avg_cost == 10.0


def test_buy_twice_computes_weighted_avg_cost():
    p = Portfolio(cash=1_000_000.0)
    p.apply(_buy_fill(qty=100, price=10.0))
    p.apply(_buy_fill(qty=100, price=12.0))
    # avg = (100*10 + 100*12) / 200 = 11
    assert p.positions["000001.SZ"].avg_cost == pytest.approx(11.0)
    assert p.positions["000001.SZ"].quantity == 200


def test_sell_increases_cash_and_reduces_position():
    p = Portfolio(cash=1_000_000.0)
    p.apply(_buy_fill(qty=100, price=10.0))
    p.apply(_sell_fill(qty=100, price=11.0, commission=3.3))
    # cash = (1e6 - 1003) + (1100 - 3.3 - 1.1) = 998997 + 1095.6 = 1,000,092.6
    assert p.cash == pytest.approx(1_000_092.6)
    assert "000001.SZ" not in p.positions  # 清仓后移除


def test_partial_sell_keeps_position():
    p = Portfolio(cash=1_000_000.0)
    p.apply(_buy_fill(qty=100, price=10.0))
    p.apply(_sell_fill(qty=40, price=11.0, commission=1.32))
    assert p.positions["000001.SZ"].quantity == 60


def test_mark_to_market_updates_last_price():
    p = Portfolio(cash=1_000_000.0)
    p.apply(_buy_fill(qty=100, price=10.0))
    p.mark_to_market({"000001.SZ": 11.0})
    assert p.positions["000001.SZ"].last_price == 11.0
    assert p.market_value() == pytest.approx(999_997.0 + 1100.0)


def test_sell_more_than_held_raises():
    p = Portfolio(cash=1_000_000.0)
    p.apply(_buy_fill(qty=100, price=10.0))
    with pytest.raises(ValueError):
        p.apply(_sell_fill(qty=200, price=11.0))


def test_snapshot_returns_holding():
    from datetime import date as D
    p = Portfolio(cash=1_000_000.0)
    p.apply(_buy_fill(qty=100, price=10.0))
    snap = p.snapshot(D(2024, 1, 3))
    assert snap.cash == pytest.approx(998_997.0)
    assert "000001.SZ" in snap.positions
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_portfolio.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/engine/portfolio.py`:
```python
"""账户/持仓状态机。纯逻辑,不依赖外部服务。"""
from datetime import date

from stockbacktest.models.engine import Fill, Position
from stockbacktest.models.result import Holding


class Portfolio:
    """账户状态:现金 + 持仓。撮合后调用 apply 更新。"""

    def __init__(self, cash: float):
        self.cash = cash
        self.positions: dict[str, Position] = {}

    def apply(self, fill: Fill) -> None:
        """应用一笔成交,更新现金与持仓。"""
        cost = fill.price * fill.quantity
        if fill.direction == "buy":
            self.cash -= cost + fill.commission
            pos = self.positions.get(fill.symbol)
            if pos is None:
                self.positions[fill.symbol] = Position(
                    symbol=fill.symbol, quantity=fill.quantity,
                    avg_cost=fill.price, last_price=fill.price,
                )
            else:
                new_qty = pos.quantity + fill.quantity
                new_avg = (pos.quantity * pos.avg_cost + fill.quantity * fill.price) / new_qty
                pos.quantity = new_qty
                pos.avg_cost = new_avg
        else:  # sell
            pos = self.positions.get(fill.symbol)
            if pos is None or pos.quantity < fill.quantity:
                raise ValueError(f"卖出超过持仓: {fill.symbol} 持仓 {pos.quantity if pos else 0} 卖 {fill.quantity}")
            proceeds = cost - fill.commission - fill.stamp_tax
            self.cash += proceeds
            pos.quantity -= fill.quantity
            if pos.quantity == 0:
                del self.positions[fill.symbol]

    def mark_to_market(self, prices: dict[str, float]) -> None:
        """用最新价更新持仓的 last_price。"""
        for symbol, price in prices.items():
            if symbol in self.positions:
                self.positions[symbol].last_price = price

    def market_value(self) -> float:
        """总市值(现金 + 持仓)。"""
        return self.cash + sum(p.market_value() for p in self.positions.values())

    def position_value(self, symbol: str) -> float:
        pos = self.positions.get(symbol)
        return pos.market_value() if pos else 0.0

    def snapshot(self, d: date) -> Holding:
        """生成当日持仓快照。"""
        return Holding(
            date=d, cash=self.cash,
            positions={s: (p.quantity, p.avg_cost) for s, p in self.positions.items()},
        )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_portfolio.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/engine/portfolio.py tests/unit/test_portfolio.py
git commit -m "feat(engine): add Portfolio state machine"
```

---

## Task 9: 撮合器(Matcher)

**Files:**
- Create: `src/stockbacktest/engine/matcher.py`
- Test: `tests/unit/test_matcher.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_matcher.py`:
```python
from datetime import date, datetime
import pytest
from stockbacktest.engine.matcher import Matcher
from stockbacktest.models.engine import Bar, OrderIntent


def _bar(symbol="000001.SZ", open=10.0, high=10.5, low=9.8, close=10.2,
         volume=1_000_000, d=date(2024, 1, 3)):
    return Bar(symbol=symbol, date=d, open=open, high=high, low=low,
               close=close, volume=volume)


def test_buy_fills_at_open_plus_slippage():
    m = Matcher(commission_rate=0.0003, stamp_tax_rate=0.001, slippage_bps=5.0)
    oi = OrderIntent(symbol="000001.SZ", direction="buy", quantity=100)
    fill = m.fill(oi, _bar(open=10.0))
    # slippage = 5bps = 0.0005, price = 10 * (1 + 0.0005) = 10.005
    assert fill.price == pytest.approx(10.005)
    assert fill.direction == "buy"
    assert fill.quantity == 100
    # commission = max(5, 10.005 * 100 * 0.0003) = max(5, 0.30015) = 5
    assert fill.commission == pytest.approx(5.0)
    assert fill.stamp_tax == 0.0


def test_sell_fills_at_open_minus_slippage_and_charges_stamp_tax():
    m = Matcher(commission_rate=0.0003, stamp_tax_rate=0.001, slippage_bps=5.0)
    oi = OrderIntent(symbol="000001.SZ", direction="sell", quantity=100)
    fill = m.fill(oi, _bar(open=10.0))
    # price = 10 * (1 - 0.0005) = 9.995
    assert fill.price == pytest.approx(9.995)
    # commission = max(5, 9.995 * 100 * 0.0003) = 5
    assert fill.commission == pytest.approx(5.0)
    # stamp_tax = 9.995 * 100 * 0.001 = 0.9995
    assert fill.stamp_tax == pytest.approx(0.9995)


def test_large_buy_capped_at_volume_pct():
    m = Matcher(commission_rate=0.0003, stamp_tax_rate=0.001, slippage_bps=5.0)
    oi = OrderIntent(symbol="000001.SZ", direction="buy", quantity=500_000)
    fill = m.fill(oi, _bar(open=10.0, volume=1_000_000))
    # 成交量上限 25%: 250_000 股
    assert fill.quantity == 250_000


def test_limit_order_not_filled_if_price_not_reached():
    m = Matcher(commission_rate=0.0003, stamp_tax_rate=0.001, slippage_bps=5.0)
    oi = OrderIntent(symbol="000001.SZ", direction="buy", quantity=100,
                     order_type="limit", limit_price=9.0)
    fill = m.fill(oi, _bar(open=10.0, low=9.5))
    assert fill is None  # 当日 low 9.5 > 限价 9.0,未成交


def test_limit_order_filled_when_price_reached():
    m = Matcher(commission_rate=0.0003, stamp_tax_rate=0.001, slippage_bps=5.0)
    oi = OrderIntent(symbol="000001.SZ", direction="buy", quantity=100,
                     order_type="limit", limit_price=9.5)
    fill = m.fill(oi, _bar(open=10.0, low=9.4))
    assert fill is not None
    assert fill.price == pytest.approx(9.5)  # 限价成交


def test_fill_returns_none_when_bar_volume_zero():
    """停牌(无 bar)场景由调用方跳过,此处仅保护 volume=0。"""
    m = Matcher(commission_rate=0.0003, stamp_tax_rate=0.001, slippage_bps=5.0)
    oi = OrderIntent(symbol="000001.SZ", direction="buy", quantity=100)
    fill = m.fill(oi, _bar(volume=0))
    assert fill is None
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_matcher.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/engine/matcher.py`:
```python
"""撮合器:把 OrderIntent 在指定 bar 上撮合为 Fill(或 None 表示未成交)。"""
from datetime import datetime

from stockbacktest.models.engine import Bar, Fill, OrderIntent

# 单笔成交不超过当日成交量的比例
_MAX_VOLUME_PCT = 0.25
# 佣金最低值(元)
_MIN_COMMISSION = 5.0


class Matcher:
    """撮合规则:市价单按 open+滑点成交;限价单按 low/high 触发;
    成交量限制 25%。涨跌停由调用方通过 bar 缺失处理(本期简化)。"""

    def __init__(self, commission_rate: float, stamp_tax_rate: float,
                 slippage_bps: float):
        self.commission_rate = commission_rate
        self.stamp_tax_rate = stamp_tax_rate
        self.slippage_bps = slippage_bps

    def fill(self, oi: OrderIntent, bar: Bar, timestamp: datetime | None = None):
        """返回 Fill 或 None(未成交)。"""
        if bar.volume <= 0:
            return None

        # 计算成交价
        if oi.order_type == "market":
            slip = self.slippage_bps / 10_000.0
            price = bar.open * (1 + slip) if oi.direction == "buy" else bar.open * (1 - slip)
        else:  # limit
            lp = oi.limit_price
            if lp is None:
                return None
            if oi.direction == "buy" and bar.low > lp:
                return None
            if oi.direction == "sell" and bar.high < lp:
                return None
            price = lp

        # 成交量限制
        max_qty = int(bar.volume * _MAX_VOLUME_PCT)
        qty = min(oi.quantity, max_qty) if oi.quantity else 0
        if qty <= 0:
            return None

        gross = price * qty
        commission = max(_MIN_COMMISSION, gross * self.commission_rate)
        stamp_tax = gross * self.stamp_tax_rate if oi.direction == "sell" else 0.0

        return Fill(
            symbol=oi.symbol, direction=oi.direction, quantity=qty,
            price=price, commission=commission, stamp_tax=stamp_tax,
            timestamp=timestamp or datetime.combine(bar.date, datetime.min.time()),
        )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_matcher.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/engine/matcher.py tests/unit/test_matcher.py
git commit -m "feat(engine): add Matcher with slippage/fees/volume cap"
```

---

## Task 10: 风控闸门(RiskMgr)

**Files:**
- Create: `src/stockbacktest/engine/riskmgr.py`
- Test: `tests/unit/test_riskmgr.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_riskmgr.py`:
```python
from datetime import date
import pytest
from stockbacktest.engine.riskmgr import RiskMgr
from stockbacktest.engine.portfolio import Portfolio
from stockbacktest.models.engine import OrderIntent, Position


def _portfolio_with_position(qty=100, cost=10.0, price=10.0, cash=1_000_000.0):
    p = Portfolio(cash=cash)
    p.positions["000001.SZ"] = Position(symbol="000001.SZ", quantity=qty,
                                         avg_cost=cost, last_price=price)
    return p


def test_max_positions_rejects_new_buy_when_full():
    rm = RiskMgr(max_positions=1, max_position_pct=1.0, stop_loss_pct=None)
    port = _portfolio_with_position()
    oi = OrderIntent(symbol="600000.SH", direction="buy", quantity=100)
    approved = rm.check(oi, port)
    assert approved is None  # 已持 1 个标的,不允许新增


def test_max_positions_allows_buy_into_empty():
    rm = RiskMgr(max_positions=1, max_position_pct=1.0, stop_loss_pct=None)
    port = Portfolio(cash=1_000_000.0)
    oi = OrderIntent(symbol="000001.SZ", direction="buy", quantity=100)
    assert rm.check(oi, port) is not None


def test_max_position_pct_caps_quantity():
    rm = RiskMgr(max_positions=10, max_position_pct=0.3, stop_loss_pct=None)
    port = Portfolio(cash=1_000_000.0)
    # target_pct 0.5 > 上限 0.3 → 应被压到 0.3
    oi = OrderIntent(symbol="000001.SZ", direction="buy", target_pct=0.5)
    approved = rm.check(oi, port)
    assert approved.target_pct == pytest.approx(0.3)


def test_stop_loss_blocks_buy_when_position_below_stop():
    rm = RiskMgr(max_positions=10, max_position_pct=1.0, stop_loss_pct=0.10)
    # 持仓成本 10,现价 8.5(跌 15%)→ 已触发止损,禁止加仓
    port = _portfolio_with_position(qty=100, cost=10.0, price=8.5)
    oi = OrderIntent(symbol="000001.SZ", direction="buy", quantity=10)
    assert rm.check(oi, port) is None


def test_stop_loss_allows_sell_to_exit():
    rm = RiskMgr(max_positions=10, max_position_pct=1.0, stop_loss_pct=0.10)
    port = _portfolio_with_position(qty=100, cost=10.0, price=8.5)
    oi = OrderIntent(symbol="000001.SZ", direction="sell", quantity=100)
    assert rm.check(oi, port) is not None


def test_sell_not_held_rejected():
    rm = RiskMgr(max_positions=10, max_position_pct=1.0, stop_loss_pct=None)
    port = Portfolio(cash=1_000_000.0)
    oi = OrderIntent(symbol="000001.SZ", direction="sell", quantity=100)
    assert rm.check(oi, port) is None
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_riskmgr.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/engine/riskmgr.py`:
```python
"""风控闸门:在 OrderIntent 提交前过滤。"""
from stockbacktest.engine.portfolio import Portfolio
from stockbacktest.models.engine import OrderIntent


class RiskMgr:
    """本期实现:max_positions、max_position_pct、stop_loss 三项。"""

    def __init__(self, max_positions: int, max_position_pct: float,
                 stop_loss_pct: float | None):
        self.max_positions = max_positions
        self.max_position_pct = max_position_pct
        self.stop_loss_pct = stop_loss_pct

    def check(self, oi: OrderIntent, portfolio: Portfolio) -> OrderIntent | None:
        """返回(可能修改后的)OrderIntent 或 None(拒绝)。"""
        pos = portfolio.positions.get(oi.symbol)

        if oi.direction == "sell":
            # 卖出:必须持有且不超过持仓量
            if pos is None or pos.quantity < (oi.quantity or 0):
                return None
            return oi

        # 买入
        # 1. 止损触发时不允许加仓(只能卖)
        if self.stop_loss_pct is not None and pos is not None:
            loss = (pos.last_price - pos.avg_cost) / pos.avg_cost
            if loss <= -self.stop_loss_pct:
                return None

        # 2. 新增标的时检查 max_positions
        if pos is None and len(portfolio.positions) >= self.max_positions:
            return None

        # 3. target_pct 上限
        if oi.target_pct is not None and oi.target_pct > self.max_position_pct:
            oi = oi.model_copy(update={"target_pct": self.max_position_pct})

        return oi
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_riskmgr.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/engine/riskmgr.py tests/unit/test_riskmgr.py
git commit -m "feat(engine): add RiskMgr with max_positions/pct/stop_loss"
```

---

## Task 11: Broker(订单管理 + T+1 冻结)

**Files:**
- Create: `src/stockbacktest/engine/broker.py`
- Test: `tests/unit/test_broker.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_broker.py`:
```python
from datetime import date, datetime
import pytest
from stockbacktest.engine.broker import Broker
from stockbacktest.engine.portfolio import Portfolio
from stockbacktest.engine.riskmgr import RiskMgr
from stockbacktest.engine.matcher import Matcher
from stockbacktest.models.engine import Bar, OrderIntent, Position


def _bar(symbol="000001.SZ", open=10.0, volume=1_000_000, d=date(2024,1,3)):
    return Bar(symbol=symbol, date=d, open=open, high=open, low=open,
               close=open, volume=volume)


def _portfolio_with(qty=0, cost=10.0, cash=1_000_000.0):
    p = Portfolio(cash=cash)
    if qty > 0:
        p.positions["000001.SZ"] = Position(symbol="000001.SZ", quantity=qty,
                                             avg_cost=cost, last_price=cost)
    return p


def _broker(max_positions=10, max_position_pct=1.0, stop_loss=None):
    return Broker(
        risk_mgr=RiskMgr(max_positions, max_position_pct, stop_loss),
        matcher=Matcher(0.0003, 0.001, 5.0),
    )


def test_buy_signal_today_fills_next_open():
    b = _broker()
    port = _portfolio_with()
    # T 日提交买入
    b.submit([OrderIntent(symbol="000001.SZ", direction="buy", quantity=100)])
    # T 日撮合(无 pending,无 fill)
    fills_t = b.process_pending(date(2024,1,3), {"000001.SZ": _bar(open=10.0, d=date(2024,1,3))}, port)
    assert fills_t == []
    # T+1 撮合(昨日 pending 今日成交)
    fills_t1 = b.process_pending(date(2024,1,4), {"000001.SZ": _bar(open=10.5, d=date(2024,1,4))}, port)
    assert len(fills_t1) == 1
    assert fills_t1[0].price == pytest.approx(10.5 * (1 + 0.0005))
    assert port.positions["000001.SZ"].quantity == 100


def test_t_plus_1_freeze_blocks_same_day_sell():
    """A 股规则:T 日买入,T+1 才能卖出。"""
    b = _broker()
    port = _portfolio_with()
    # T 日买入
    b.submit([OrderIntent(symbol="000001.SZ", direction="buy", quantity=100)])
    b.process_pending(date(2024,1,3), {"000001.SZ": _bar(d=date(2024,1,3))}, port)
    b.process_pending(date(2024,1,4), {"000001.SZ": _bar(d=date(2024,1,4))}, port)
    # 假设 T+1 日(1/4)尝试卖出 → 应被拒(当日买入冻结)
    # 本期简化:Broker 跟踪 last_buy_date,sell 当日不可
    b.submit([OrderIntent(symbol="000001.SZ", direction="sell", quantity=100)])
    fills = b.process_pending(date(2024,1,4), {"000001.SZ": _bar(d=date(2024,1,4))}, port)
    assert fills == []  # T+1 卖出被冻结(1/4 当日买入)
    # T+2(1/5)卖出应成交
    fills2 = b.process_pending(date(2024,1,5), {"000001.SZ": _bar(d=date(2024,1,5))}, port)
    assert len(fills2) == 1


def test_rejected_by_riskmgr_not_submitted():
    b = _broker(max_positions=1, max_position_pct=1.0, stop_loss=None)
    port = _portfolio_with(qty=100)
    b.submit([OrderIntent(symbol="600000.SH", direction="buy", quantity=100)])
    # 无 pending(被风控拒绝)
    fills = b.process_pending(date(2024,1,4), {"600000.SH": _bar(symbol="600000.SH")}, port)
    assert fills == []
```

> 注:T+1 测试中,买入在 1/3 提交、1/4 成交;`last_buy_date` 应记为 1/4(成交日)。1/4 当日卖被冻结,1/5 才可卖。这与 A 股规则一致。

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_broker.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/engine/broker.py`:
```python
"""订单管理:T+1 冻结、pending→filled 生命周期。"""
from datetime import date

from stockbacktest.engine.matcher import Matcher
from stockbacktest.engine.portfolio import Portfolio
from stockbacktest.engine.riskmgr import RiskMgr
from stockbacktest.models.engine import Bar, Fill, OrderIntent


class Broker:
    """接收 OrderIntent → 风控 → 暂存 → 次日撮合。跟踪 T+1 冻结。"""

    def __init__(self, risk_mgr: RiskMgr, matcher: Matcher):
        self.risk_mgr = risk_mgr
        self.matcher = matcher
        self._pending: list[OrderIntent] = []
        # symbol -> 最近一次买入成交日(T+1 冻结依据)
        self._last_buy_fill_date: dict[str, date] = {}

    def submit(self, intents: list[OrderIntent]) -> None:
        """T 日提交:经风控过滤后进入 pending。"""
        for oi in intents:
            # T+1 检查:卖出标的若当日才买入,冻结
            if oi.direction == "sell":
                last_buy = self._last_buy_fill_date.get(oi.symbol)
                # 检查将在 process_pending 中按成交日判断
            approved = self.risk_mgr.check(oi, portfolio=self._peek_portfolio())
            if approved is not None:
                self._pending.append(approved)

    # 注:Broker 需访问 Portfolio 做风控;通过 process_pending 传入。
    # 为 submit 阶段提供 portfolio,改用显式参数:
    def submit_with_portfolio(self, intents: list[OrderIntent],
                             portfolio: Portfolio) -> None:
        for oi in intents:
            approved = self.risk_mgr.check(oi, portfolio)
            if approved is not None:
                self._pending.append(approved)

    # 兼容旧接口(无 portfolio 时跳过风控,仅供测试)
    def _peek_portfolio(self) -> Portfolio:
        return Portfolio(cash=0.0)

    def process_pending(self, today: date, bars: dict[str, Bar],
                        portfolio: Portfolio) -> list[Fill]:
        """次日撮合 pending 订单,返回当日成交列表。"""
        fills: list[Fill] = []
        remaining: list[OrderIntent] = []
        for oi in self._pending:
            bar = bars.get(oi.symbol)
            if bar is None:
                remaining.append(oi)  # 停牌,继续挂单
                continue
            # T+1 冻结:卖出标的若今日才买入成交,不可卖
            if oi.direction == "sell":
                last_buy = self._last_buy_fill_date.get(oi.symbol)
                if last_buy == today:
                    remaining.append(oi)
                    continue
            fill = self.matcher.fill(oi, bar)
            if fill is None:
                remaining.append(oi)  # 未成交(限价未到/无成交量)
                continue
            portfolio.apply(fill)
            if fill.direction == "buy":
                self._last_buy_fill_date[oi.symbol] = today
            fills.append(fill)
        self._pending = remaining
        return fills

    @property
    def pending(self) -> list[OrderIntent]:
        return list(self._pending)
```

> 修正:测试用 `submit` 无 portfolio 路径会跳过风控。需调整测试用 `submit_with_portfolio`,或在 `submit` 中也接 portfolio。下面更新测试以使用 `submit_with_portfolio`。

- [ ] **Step 4: 更新测试使用正确接口并运行**

修改 `tests/unit/test_broker.py` 中所有 `b.submit([...])` 为 `b.submit_with_portfolio([...], port)`:

替换:
```python
    b.submit([OrderIntent(symbol="000001.SZ", direction="buy", quantity=100)])
```
为:
```python
    b.submit_with_portfolio([OrderIntent(symbol="000001.SZ", direction="buy", quantity=100)], port)
```

替换:
```python
    b.submit([OrderIntent(symbol="600000.SH", direction="buy", quantity=100)])
```
为:
```python
    b.submit_with_portfolio([OrderIntent(symbol="600000.SH", direction="buy", quantity=100)], port)
```

替换 T+1 测试中:
```python
    b.submit([OrderIntent(symbol="000001.SZ", direction="sell", quantity=100)])
```
为:
```python
    b.submit_with_portfolio([OrderIntent(symbol="000001.SZ", direction="sell", quantity=100)], port)
```

Run: `pytest tests/unit/test_broker.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/engine/broker.py tests/unit/test_broker.py
git commit -m "feat(engine): add Broker with T+1 freeze and pending lifecycle"
```

---

## Task 12: 绩效指标计算(MetricsCalc)

**Files:**
- Create: `src/stockbacktest/engine/metrics.py`
- Test: `tests/unit/test_metrics.py`

- [ ] **Step 1: 写失败测试**

`tests/unit/test_metrics.py`:
```python
from datetime import date
import numpy as np
import pandas as pd
import pytest
from stockbacktest.engine.metrics import MetricsCalc
from stockbacktest.models.engine import Fill
from stockbacktest.models.result import PerformanceMetrics, Trade


def _equity_series(returns: list[float], start=1_000_000.0):
    """从日收益率序列构造净值 DataFrame。"""
    eq = [start]
    for r in returns:
        eq.append(eq[-1] * (1 + r))
    dates = pd.date_range("2024-01-02", periods=len(eq))
    return pd.DataFrame({"date": dates, "equity": eq})


def test_total_return():
    eq = _equity_series([0.10])  # +10%
    m = MetricsCalc().compute(eq, trades=[], benchmark_returns=pd.Series([0.0]))
    assert m.total_return == pytest.approx(0.10, abs=1e-6)


def test_annual_return_scaling():
    # 252 个交易日,每日 +0.01% → 年化约 (1.001^252 - 1)
    daily = [0.001] * 252
    eq = _equity_series(daily)
    m = MetricsCalc().compute(eq, trades=[], benchmark_returns=pd.Series(daily))
    expected = (1.001 ** 252) - 1
    assert m.annual_return == pytest.approx(expected, abs=1e-4)


def test_max_drawdown():
    # 涨到 1.1M 再跌到 0.99M → 回撤约 -10%
    eq = _equity_series([0.10, -0.10])
    m = MetricsCalc().compute(eq, trades=[], benchmark_returns=pd.Series([0.0, 0.0]))
    # peak=1.1M, trough=0.99M → dd = 0.99/1.1 - 1 = -0.1
    assert m.max_drawdown == pytest.approx(-0.10, abs=1e-3)


def test_sharpe_ratio_zero_vol_returns_zero():
    eq = _equity_series([0.0] * 10)
    m = MetricsCalc().compute(eq, trades=[], benchmark_returns=pd.Series([0.0]*10))
    assert m.sharpe_ratio == 0.0


def test_win_rate_and_profit_factor():
    # 3 笔交易:盈 +100, 盈 +50, 亏 -30
    trades = [
        Trade(symbol="A", direction="sell", quantity=10, price=11, commission=0,
              stamp_tax=0, timestamp=pd.Timestamp("2024-01-03 09:30")),
        Trade(symbol="B", direction="sell", quantity=10, price=15, commission=0,
              stamp_tax=0, timestamp=pd.Timestamp("2024-01-04 09:30")),
        Trade(symbol="C", direction="sell", quantity=10, price=7, commission=0,
              stamp_tax=0, timestamp=pd.Timestamp("2024-01-05 09:30")),
    ]
    # 配对盈亏需持仓成本;本期简化:用 trades 的"卖出金额 - 假设成本"作 PnL
    # 实现中以 fill 配对计算。测试用直接构造:
    eq = _equity_series([0.0])
    m = MetricsCalc().compute(eq, trades=trades, benchmark_returns=pd.Series([0.0]),
                              trade_pnls=[100.0, 50.0, -30.0])
    assert m.win_rate == pytest.approx(2/3)
    assert m.profit_factor == pytest.approx(150.0 / 30.0)


def test_alpha_beta_regression():
    # 构造策略收益 = 0.5 * 基准收益 + 0.02(常数 alpha)
    rng = np.random.default_rng(42)
    bench = rng.normal(0.001, 0.01, 100)
    strat = 0.5 * bench + 0.02 / 100
    eq = _equity_series(list(strat))
    bench_eq = (1 + pd.Series(bench)).cumprod() * 1_000_000
    bench_df = pd.DataFrame({"date": eq["date"], "equity": bench_eq})
    m = MetricsCalc().compute(eq, trades=[], benchmark_returns=pd.Series(bench),
                              benchmark_equity=bench_df["equity"])
    assert m.beta == pytest.approx(0.5, abs=0.1)
    assert m.alpha > 0
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_metrics.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/engine/metrics.py`:
```python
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
            bench_ret_series = benchmark_equity.pct_change().dropna()
            if len(bench_ret_series) == len(daily_ret) and daily_ret.std() > 0 and bench_ret_series.std() > 0:
                cov = np.cov(daily_ret, bench_ret_series)[0, 1]
                beta = float(cov / bench_ret_series.var())
                alpha = float(daily_ret.mean() - beta * bench_ret_series.mean()) * _TRADING_DAYS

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
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_metrics.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/engine/metrics.py tests/unit/test_metrics.py
git commit -m "feat(engine): add MetricsCalc with sharpe/drawdown/alpha/beta"
```

---

## Task 13: 测试 fixture(sample_bars.csv)

**Files:**
- Create: `tests/conftest.py`
- Create: `tests/fixtures/sample_bars.csv`

- [ ] **Step 1: 生成固定测试数据(10 标的 × 20 交易日)**

`tests/fixtures/sample_bars.csv`:
```csv
symbol,date,open,high,low,close,volume
000001.SZ,2024-01-02,10.00,10.20,9.90,10.10,1000000
000001.SZ,2024-01-03,10.10,10.30,10.05,10.25,1100000
000001.SZ,2024-01-04,10.25,10.40,10.20,10.35,1200000
000001.SZ,2024-01-05,10.35,10.50,10.30,10.45,1300000
000001.SZ,2024-01-08,10.45,10.60,10.40,10.55,1400000
000001.SZ,2024-01-09,10.55,10.70,10.50,10.65,1500000
000001.SZ,2024-01-10,10.65,10.80,10.60,10.75,1600000
000001.SZ,2024-01-11,10.75,10.90,10.70,10.85,1700000
000001.SZ,2024-01-12,10.85,11.00,10.80,10.95,1800000
000001.SZ,2024-01-15,10.95,11.10,10.90,11.05,1900000
000001.SZ,2024-01-16,11.05,11.20,11.00,11.15,2000000
000001.SZ,2024-01-17,11.15,11.30,11.10,11.25,2100000
000001.SZ,2024-01-18,11.25,11.40,11.20,11.35,2200000
000001.SZ,2024-01-19,11.35,11.50,11.30,11.45,2300000
000001.SZ,2024-01-22,11.45,11.60,11.40,11.55,2400000
000001.SZ,2024-01-23,11.55,11.70,11.50,11.65,2500000
000001.SZ,2024-01-24,11.65,11.80,11.60,11.75,2600000
000001.SZ,2024-01-25,11.75,11.90,11.70,11.85,2700000
000001.SZ,2024-01-26,11.85,12.00,11.80,11.95,2800000
000001.SZ,2024-01-29,11.95,12.10,11.90,12.05,2900000
000002.SZ,2024-01-02,20.00,20.20,19.90,20.10,500000
000002.SZ,2024-01-03,20.10,20.30,20.05,20.25,510000
000002.SZ,2024-01-04,20.25,20.40,20.20,20.35,520000
000002.SZ,2024-01-05,20.35,20.50,20.30,20.45,530000
000002.SZ,2024-01-08,20.45,20.60,20.40,20.55,540000
000002.SZ,2024-01-09,20.55,20.70,20.50,20.65,550000
000002.SZ,2024-01-10,20.65,20.80,20.60,20.75,560000
000002.SZ,2024-01-11,20.75,20.90,20.70,20.85,570000
000002.SZ,2024-01-12,20.85,21.00,20.80,20.95,580000
000002.SZ,2024-01-15,20.95,21.10,20.90,21.05,590000
000002.SZ,2024-01-16,21.05,21.20,21.00,21.15,600000
000002.SZ,2024-01-17,21.15,21.30,21.10,21.25,610000
000002.SZ,2024-01-18,21.25,21.40,21.20,21.35,620000
000002.SZ,2024-01-19,21.35,21.50,21.30,21.45,630000
000002.SZ,2024-01-22,21.45,21.60,21.40,21.55,640000
000002.SZ,2024-01-23,21.55,21.70,21.50,21.65,650000
000002.SZ,2024-01-24,21.65,21.80,21.60,21.75,660000
000002.SZ,2024-01-25,21.75,21.90,21.70,21.85,670000
000002.SZ,2024-01-26,21.85,22.00,21.80,21.95,680000
000002.SZ,2024-01-29,21.95,22.10,21.90,22.05,690000
```

- [ ] **Step 2: 创建 conftest.py**

`tests/conftest.py`:
```python
from pathlib import Path
import pandas as pd
import pytest


@pytest.fixture
def sample_bars() -> pd.DataFrame:
    """加载固定测试数据(2 标的 × 20 交易日)。"""
    path = Path(__file__).parent / "fixtures" / "sample_bars.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    return df


@pytest.fixture
def sample_bars_by_symbol(sample_bars) -> dict[str, pd.DataFrame]:
    """按 symbol 分组的行情。"""
    return {sym: g.reset_index(drop=True) for sym, g in sample_bars.groupby("symbol")}
```

- [ ] **Step 3: 验证 fixture 加载**

Run: `pytest --collect-only tests/`
Expected: 无错误,所有测试可收集。

Run(临时验证):
```bash
python -c "import pandas as pd; df = pd.read_csv('tests/fixtures/sample_bars.csv', parse_dates=['date']); print(df.shape, df['symbol'].unique())"
```
Expected: `(40, 7) ['000001.SZ' '000002.SZ']`

- [ ] **Step 4: Commit**

```bash
git add tests/conftest.py tests/fixtures/sample_bars.csv
git commit -m "test: add sample_bars fixture for deterministic testing"
```

---

## Task 14: DataFeed(akshare 适配 + Parquet 缓存)

**Files:**
- Create: `src/stockbacktest/engine/datafeed.py`
- Test: `tests/unit/test_datafeed.py`

- [ ] **Step 1: 写失败测试(用 fixture,不打网络)**

`tests/unit/test_datafeed.py`:
```python
from datetime import date
from pathlib import Path
import pandas as pd
import pytest
from stockbacktest.engine.datafeed import DataFeed


def test_load_from_csv_fallback(tmp_path, sample_bars_by_symbol):
    """当无 akshare 时,从 CSV 加载(测试用)。"""
    # 写入 CSV 缓存
    for sym, df in sample_bars_by_symbol.items():
        df.to_csv(tmp_path / f"{sym}.csv", index=False)
    feed = DataFeed(cache_dir=tmp_path, use_akshare=False)
    bars = feed.fetch(["000001.SZ"], date(2024, 1, 2), date(2024, 1, 15))
    assert "000001.SZ" in bars
    assert len(bars["000001.SZ"]) == 10  # 1/2 ~ 1/15 共 10 个交易日


def test_emit_bars_aligned_by_date(tmp_path, sample_bars_by_symbol):
    """emit_bars 按日期对齐 yield Bar。"""
    for sym, df in sample_bars_by_symbol.items():
        df.to_csv(tmp_path / f"{sym}.csv", index=False)
    feed = DataFeed(cache_dir=tmp_path, use_akshare=False)
    dates = []
    for d, bar_map in feed.emit_bars(["000001.SZ", "000002.SZ"],
                                      date(2024, 1, 2), date(2024, 1, 4)):
        dates.append(d)
        assert set(bar_map.keys()) == {"000001.SZ", "000002.SZ"}
    assert dates == [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]


def test_missing_symbol_skipped(tmp_path, sample_bars_by_symbol):
    """无数据的标的在 emit_bars 中跳过(不出现在 bar_map)。"""
    for sym, df in sample_bars_by_symbol.items():
        df.to_csv(tmp_path / f"{sym}.csv", index=False)
    feed = DataFeed(cache_dir=tmp_path, use_akshare=False)
    for d, bar_map in feed.emit_bars(["000001.SZ", "999999.SZ"],
                                      date(2024, 1, 2), date(2024, 1, 3)):
        assert "000001.SZ" in bar_map
        assert "999999.SZ" not in bar_map
        break


def test_parquet_cache_written(tmp_path, sample_bars_by_symbol):
    """fetch 后写入 Parquet 缓存。"""
    for sym, df in sample_bars_by_symbol.items():
        df.to_csv(tmp_path / f"{sym}.csv", index=False)
    feed = DataFeed(cache_dir=tmp_path / "cache", use_akshare=False)
    feed.fetch(["000001.SZ"], date(2024, 1, 2), date(2024, 1, 5))
    parquet = tmp_path / "cache" / "000001.SZ.parquet"
    assert parquet.exists()
    df = pd.read_parquet(parquet)
    assert len(df) > 0
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/unit/test_datafeed.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/engine/datafeed.py`:
```python
"""数据适配层:akshare 拉取 + Parquet 缓存。测试用 CSV fallback。"""
from datetime import date
from pathlib import Path

import pandas as pd

from stockbacktest.models.engine import Bar


class DataFeed:
    """统一行情来源。优先读 Parquet 缓存,否则 akshare(或 CSV fallback)。"""

    def __init__(self, cache_dir: Path, use_akshare: bool = True):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_akshare = use_akshare

    def fetch(self, symbols: list[str], start: date, end: date) -> dict[str, pd.DataFrame]:
        """返回 {symbol: DataFrame[date,open,high,low,close,volume]}。"""
        out: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            df = self._load_one(sym, start, end)
            if df is not None and len(df) > 0:
                out[sym] = df
        return out

    def emit_bars(self, symbols: list[str], start: date, end: date):
        """按日期对齐 yield (date, {symbol: Bar})。停牌标的当日缺省。"""
        data = self.fetch(symbols, start, end)
        # 合并所有日期
        all_dates: list[date] = sorted({
            d.date() for df in data.values() for d in df["date"]
            if start <= d.date() <= end
        })
        for d in all_dates:
            bar_map: dict[str, Bar] = {}
            for sym, df in data.items():
                row = df[df["date"].dt.date == d]
                if len(row) == 0:
                    continue  # 停牌
                r = row.iloc[0]
                bar_map[sym] = Bar(
                    symbol=sym, date=d,
                    open=float(r["open"]), high=float(r["high"]),
                    low=float(r["low"]), close=float(r["close"]),
                    volume=float(r["volume"]),
                )
            yield d, bar_map

    def _load_one(self, symbol: str, start: date, end: date) -> pd.DataFrame | None:
        parquet = self.cache_dir / f"{symbol}.parquet"
        if parquet.exists():
            df = pd.read_parquet(parquet)
        elif not self.use_akshare:
            # CSV fallback(测试用)
            csv = self.cache_dir / f"{symbol}.csv"
            if not csv.exists():
                return None
            df = pd.read_csv(csv, parse_dates=["date"])
            df.to_parquet(parquet, index=False)  # 缓存
        else:
            df = self._fetch_akshare(symbol)
            if df is not None:
                df.to_parquet(parquet, index=False)
        if df is None:
            return None
        df = df[(df["date"].dt.date >= start) & (df["date"].dt.date <= end)]
        return df.reset_index(drop=True)

    def _fetch_akshare(self, symbol: str) -> pd.DataFrame | None:
        """从 akshare 拉取后复权日线。返回统一 schema。"""
        try:
            import akshare as ak
        except ImportError:
            return None
        try:
            # akshare stock_zh_a_hist 接受 6 位代码
            code = symbol.split(".")[0]
            raw = ak.stock_zh_a_hist(symbol=code, period="daily",
                                     start_date="20100101", end_date="21001231",
                                     adjust="hfq")
            raw = raw.rename(columns={
                "日期": "date", "开盘": "open", "最高": "high",
                "最低": "low", "收盘": "close", "成交量": "volume",
            })
            raw["date"] = pd.to_datetime(raw["date"])
            return raw[["date", "open", "high", "low", "close", "volume"]]
        except Exception:
            return None
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/unit/test_datafeed.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/engine/datafeed.py tests/unit/test_datafeed.py
git commit -m "feat(engine): add DataFeed with akshare adapter and Parquet cache"
```

---

## Task 15: 回测引擎主类(Backtester)

**Files:**
- Create: `src/stockbacktest/engine/backtester.py`
- Test: `tests/integration/test_backtester.py`

- [ ] **Step 1: 写失败测试(端到端,用 sample_bars)**

`tests/integration/test_backtester.py`:
```python
from datetime import date
from pathlib import Path
import pandas as pd
import pytest
from stockbacktest.engine.backtester import Backtester
from stockbacktest.engine.strategy import Strategy, BarContext, SessionContext
from stockbacktest.engine.datafeed import DataFeed
from stockbacktest.models.config import BacktestConfig
from stockbacktest.models.engine import OrderIntent
from stockbacktest.models.result import BacktestResult


class BuyAndHold(Strategy):
    """第一日全仓买入第一个标的,持有到底。"""
    def __init__(self):
        self.bought = False

    def on_bar(self, ctx: BarContext):
        if not self.bought and ctx.bar.symbol == "000001.SZ":
            self.bought = True
            return [OrderIntent(symbol="000001.SZ", direction="buy", target_pct=0.99)]
        return []


@pytest.fixture
def datafeed(tmp_path, sample_bars_by_symbol):
    cache = tmp_path / "cache"
    cache.mkdir()
    for sym, df in sample_bars_by_symbol.items():
        df.to_csv(cache / f"{sym}.csv", index=False)
    return DataFeed(cache_dir=cache, use_akshare=False)


def test_backtester_runs_buy_and_hold(datafeed):
    cfg = BacktestConfig(
        universe=["000001.SZ", "000002.SZ"],
        start_date=date(2024, 1, 2),
        end_date=date(2024, 1, 29),
        initial_capital=1_000_000.0,
    )
    engine = Backtester(cfg, datafeed=datafeed)
    result = engine.run(BuyAndHold())
    assert isinstance(result, BacktestResult)
    assert result.iteration == 1
    assert len(result.trades) == 1
    assert result.trades[0].direction == "buy"
    assert len(result.equity_curve) > 0
    assert result.metrics.total_return != 0  # 价格上涨


def test_backtester_equity_starts_at_initial_capital(datafeed):
    cfg = BacktestConfig(
        universe=["000001.SZ"],
        start_date=date(2024, 1, 2),
        end_date=date(2024, 1, 15),
        initial_capital=1_000_000.0,
    )
    engine = Backtester(cfg, datafeed=datafeed)
    result = engine.run(BuyAndHold())
    assert result.equity_curve["equity"].iloc[0] == pytest.approx(1_000_000.0)


def test_backtester_holdings_recorded_each_day(datafeed):
    cfg = BacktestConfig(
        universe=["000001.SZ"],
        start_date=date(2024, 1, 2),
        end_date=date(2024, 1, 8),
    )
    engine = Backtester(cfg, datafeed=datafeed)
    result = engine.run(BuyAndHold())
    # 1/2 ~ 1/8 共 5 个交易日
    assert len(result.holdings) == 5
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/integration/test_backtester.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: 实现**

`src/stockbacktest/engine/backtester.py`:
```python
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
from stockbacktest.models.engine import Bar
from stockbacktest.models.result import BacktestResult, Trade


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
        equity_records: list[dict] = []
        holdings: list = []

        # 按日推进
        for today, bar_map in self.datafeed.emit_bars(cfg.universe, cfg.start_date, cfg.end_date):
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
            intents = []
            for sym, bar in bar_map.items():
                history = self._history_up_to(all_bars, sym, today)
                ctx = BarContext(date_=today, bar=bar, history=history,
                                 portfolio=portfolio, universe=universe)
                intents.extend(strategy.on_bar(ctx))

            # 4. 提交新订单(经风控 → pending)
            broker.submit_with_portfolio(intents, portfolio)

            # 5. 记录净值与持仓
            equity_records.append({"date": today, "equity": portfolio.market_value()})
            holdings.append(portfolio.snapshot(today))

        strategy.on_session_end(sess_ctx)

        # 构造结果
        equity_curve = pd.DataFrame(equity_records)
        if len(equity_curve) == 0:
            equity_curve = pd.DataFrame({"date": [cfg.start_date], "equity": [cfg.initial_capital]})

        # 基准收益(简化:用 universe 第一个标的或固定 0)
        bench_ret = pd.Series([0.0] * max(len(equity_curve) - 1, 0))

        metrics = MetricsCalc().compute(equity_curve, trades, bench_ret)
        return BacktestResult(
            trades=trades, equity_curve=equity_curve, holdings=holdings,
            metrics=metrics, in_sample=in_sample, iteration=iteration,
        )

    def _history_up_to(self, all_bars: dict, symbol: str, today: date) -> pd.DataFrame:
        """返回某标的截至 today(含)的行情历史。"""
        df = all_bars.get(symbol)
        if df is None:
            return pd.DataFrame()
        return df[df["date"].dt.date <= today].reset_index(drop=True)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/integration/test_backtester.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/engine/backtester.py tests/integration/test_backtester.py
git commit -m "feat(engine): add Backtester orchestrating full event loop"
```

---

## Task 16: 公开 API 导出与全量回归

**Files:**
- Modify: `src/stockbacktest/__init__.py`
- Test: 全量回归

- [ ] **Step 1: 更新 `__init__.py` 暴露公开 API**

`src/stockbacktest/__init__.py`:
```python
"""stockbacktest: stock backtesting with LLM agents."""
__version__ = "0.1.0"

from stockbacktest.engine.backtester import Backtester
from stockbacktest.engine.strategy import Strategy, BarContext, SessionContext
from stockbacktest.models.config import BacktestConfig
from stockbacktest.models.engine import Bar, OrderIntent, Fill, Position
from stockbacktest.models.result import BacktestResult, PerformanceMetrics, Trade, Holding
from stockbacktest.models.strategy import StrategySpec

__all__ = [
    "Backtester", "Strategy", "BarContext", "SessionContext",
    "BacktestConfig", "Bar", "OrderIntent", "Fill", "Position",
    "BacktestResult", "PerformanceMetrics", "Trade", "Holding",
    "StrategySpec",
]
```

- [ ] **Step 2: 运行全量测试**

Run: `pytest -v`
Expected: 所有单元 + 集成测试通过(约 50+ 用例)。

- [ ] **Step 3: 运行 lint 与类型检查**

Run: `ruff check src tests`
Expected: 无错误(或仅风格警告,可忽略)。

Run: `mypy src`
Expected: 无类型错误(或仅第三方库缺失 stub 警告)。

- [ ] **Step 4: 验证 import 公开 API**

Run:
```bash
python -c "from stockbacktest import Backtester, Strategy, BacktestConfig; print('OK')"
```
Expected: 输出 `OK`

- [ ] **Step 5: Commit**

```bash
git add src/stockbacktest/__init__.py
git commit -m "feat: expose public API in package __init__"
```

---

## 完成标准

本计划完成后,系统具备:

1. ✅ 完整的数据契约(`models/`):`BacktestConfig`、`StrategySpec`、`BacktestResult` 等所有 Pydantic 模型
2. ✅ 事件驱动回测引擎(`engine/`):`Strategy` 基类、`Portfolio`、`Matcher`、`RiskMgr`、`Broker`、`MetricsCalc`、`DataFeed`、`Backtester`
3. ✅ A 股规则:T+1 冻结、印花税、佣金最低 5 元、滑点、成交量 25% 限制
4. ✅ 确定性绩效指标:总收益、年化、夏普、最大回撤、胜率、盈亏比、换手率、Alpha/Beta
5. ✅ 数据适配:akshare + Parquet 缓存 + CSV fallback(测试用)
6. ✅ 全量测试覆盖:单元 + 集成,无网络依赖

**用户可立即**:继承 `Strategy` 手写策略类,用 `Backtester(cfg, feed).run(MyStrategy())` 跑出完整回测结果。

**后续计划**(Plan 2-5)将在此之上构建 LLM 层、Agents、编排、CLI。

---

## 自审笔记

**Spec coverage(对照设计 7 节)**:
- 第 2 节数据契约 → Task 3-6 覆盖(config / engine / strategy / result)
- 第 3 节回测引擎 → Task 7-15 覆盖(Strategy / Portfolio / Matcher / RiskMgr / Broker / MetricsCalc / DataFeed / Backtester)
- 第 3 节指标算法表 → Task 12 MetricsCalc 全部实现
- 第 3 节撮合规则表 → Task 9 Matcher 覆盖(T+1 在 Broker、印花税在 Matcher、滑点、成交量 25%、停牌跳过)
- 复权默认后复权 → Task 14 DataFeed `_fetch_akshare` 用 `adjust="hfq"`
- 第 5 节错误处理 → Task 14 DataFeed 缺失标的跳过;Task 15 Backtester 异常传播(本期最小实现,完整错误降级在 Plan 4)

**Placeholder scan**:无 TODO/TBD,所有步骤含完整代码。

**Type consistency**:
- `OrderIntent` 字段(direction/quantity/target_pct/order_type/limit_price)在 Task 4 定义,Task 9/10/11/15 使用一致
- `Fill` 字段(symbol/direction/quantity/price/commission/stamp_tax/timestamp)在 Task 4 定义,Task 8/9/15 使用一致
- `Portfolio.apply(fill)`、`mark_to_market`、`market_value`、`snapshot` 在 Task 8 定义,Task 11/15 使用一致
- `Broker.submit_with_portfolio` / `process_pending` 在 Task 11 定义,Task 15 使用一致
- `MetricsCalc.compute` 签名(equity_curve, trades, benchmark_returns, trade_pnls, benchmark_equity)在 Task 12 定义,Task 15 调用一致
- `BacktestResult` 字段在 Task 6 定义,Task 15 产出一致

**Ambiguity check**:
- T+1 测试中 `last_buy_date` 记录为成交日(1/4)而非信号日(1/3)——已在 Task 11 实现注释明确
- 换手率算法简化为成交额/平均市值 × 2——已注明
- 基准收益本期简化为 0 或 universe 首标的,真实基准在 Plan 5 接入
