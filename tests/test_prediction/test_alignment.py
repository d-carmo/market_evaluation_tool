"""Labels, LSTM windows and live scoring must all describe the same outcome."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from prediction.labels import forward_returns
from prediction.trainer import _build_labels
from tests.test_analysis.conftest import make_enriched


def test_friday_forecast_resolves_on_monday():
    index = pd.bdate_range("2024-01-01", periods=10, tz="UTC")   # Mon..Fri, Mon..Fri
    close = pd.Series(np.arange(100.0, 110.0), index=index)
    returns = forward_returns(close, 3)
    assert returns.iloc[4] == pytest.approx(105 / 104 - 1)       # Fri -> Mon
    assert returns.iloc[0] == pytest.approx(103 / 100 - 1)       # Mon -> Thu
    assert returns.iloc[2] == pytest.approx(105 / 102 - 1)       # Wed -> Sat -> Mon


def test_unknown_and_zero_price_outcomes_are_nan():
    index = pd.date_range("2024-01-01", periods=6, tz="UTC")
    close = pd.Series([1.0, 0.0, 1.0, 1.0, 1.0, 1.0], index=index)
    returns = forward_returns(close, 3)
    assert returns.isna().tolist() == [False, True, False, True, True, True]
    assert _build_labels(close, 3, 0.005).isna().sum() == 4


def test_lstm_window_ends_on_labelled_bar(tmp_path):
    pytest.importorskip("torch")
    from prediction.lstm_trainer import LSTMTrainer
    trainer = LSTMTrainer(tmp_path, horizon=3, seq_len=4)
    rows = np.arange(20, dtype=float).reshape(10, 2)
    windows = trainer._windows(rows, np.array([3, 9]))
    assert windows.shape == (2, 4, 2)
    np.testing.assert_array_equal(windows[1], rows[-4:])   # same slice inference uses
    np.testing.assert_array_equal(windows[0][-1], rows[3])


def test_lstm_early_stopping_and_temperature_saved(tmp_path):
    pytest.importorskip("torch")
    from prediction.lstm_trainer import LSTMTrainer
    from tests.test_prediction.test_lstm import _make_mixed
    trainer = LSTMTrainer(tmp_path, horizon=3, seq_len=20, epochs=2, hidden=8)
    data = _make_mixed()
    assert trainer.train_and_save(data)
    assert trainer.load(data.ticker)[1]["temperature"] > 0


class TestOutcomePrice:
    def _bars(self, days, splits=None):
        today = datetime.now(timezone.utc).date()
        index = pd.DatetimeIndex([today + timedelta(days=d) for d in days], tz="UTC")
        return pd.DataFrame({"Close": np.arange(1.0, len(days) + 1),
                             "Stock Splits": splits or [0.0] * len(days)}, index=index), today

    def test_first_bar_on_or_after_target(self):
        from accuracy.evaluator import _outcome_price
        bars, today = self._bars([-8, -3, -2])
        assert _outcome_price(bars, today - timedelta(days=8), today - timedelta(days=5)) == 2.0

    def test_todays_bar_is_not_final(self):
        from accuracy.evaluator import _outcome_price
        bars, today = self._bars([0])
        assert _outcome_price(bars, today - timedelta(days=4), today - timedelta(days=1)) is None

    def test_later_splits_are_undone(self):
        from accuracy.evaluator import _outcome_price
        bars, today = self._bars([-20, -15, -10], splits=[3.0, 0.0, 2.0])
        # The 3:1 split was on the entry day, so the entry price already includes it.
        price = _outcome_price(bars, today - timedelta(days=20), today - timedelta(days=17))
        assert price == 2.0 * 2


def test_bar_date_round_trips_through_storage(tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from data.models import TickerReport
    from analysis import analyze
    from config import SignalWeights
    from prediction.labels import last_bar_date
    from prediction.statistical import StatisticalPredictor
    from storage.orm_models import Base
    from storage.repository import PredictionRepository

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    data = make_enriched(n=100)
    score = analyze(data, SignalWeights())
    report = TickerReport(
        ticker="TEST", market_type="stock", score=score,
        prediction=StatisticalPredictor().predict(data, score, [3, 7, 30]),
        generated_at=datetime(2024, 1, 1), bar_at=last_bar_date(data))
    with Session(engine) as db:
        repo = PredictionRepository(db)
        repo.store(report)
        rec = repo.get_latest("TEST")
        assert rec.bar_at.date() == date(2023, 4, 10)
        assert rec.extended_horizon == 30 and rec.extended_direction == "UP"
