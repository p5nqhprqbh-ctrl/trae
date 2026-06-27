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
