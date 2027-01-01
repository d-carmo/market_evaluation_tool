"""The live feedback loop: forecast -> stored votes -> scored votes -> blend weights."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from accuracy import evaluator
from accuracy.weight_optimizer import update_blend_weights
from config import SignalWeights
from data.models import CompositeScore, TickerReport
from prediction.ensemble_predictor import EnsemblePredictor
from storage.orm_models import AccuracyORM, Base, PredictionRecord
from storage.repository import PredictionRepository, TickerWeightsRepository
from tests.test_analysis.conftest import make_enriched

UP, DOWN = np.array([0.1, 0.2, 0.7]), np.array([0.7, 0.2, 0.1])


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with sessionmaker(bind=engine)() as session:
        yield session


def _store_forecast(db, tmp_path, bar):
    """Store a real three-model forecast in which only the LSTM says UP."""
    data = make_enriched(n=100, close_trend="up")
    score = CompositeScore(ticker=data.ticker, score=0.0, action="HOLD", confidence=0.0, signals=[], trend=None)
    predictor = EnsemblePredictor(model_dir=tmp_path, include_rf=True)
    with patch.object(predictor, "_xgb_proba", return_value=DOWN), \
         patch.object(predictor, "_lstm_proba", return_value=UP), \
         patch.object(predictor, "_rf_proba", return_value=DOWN):
        result = predictor.predict(data, score, [3, 7])
    PredictionRepository(db).store(TickerReport(
        ticker=data.ticker, market_type="stock", score=score, prediction=result,
        generated_at=bar, bar_at=bar))
    return data.ticker, result.current_price


def test_scored_live_forecasts_change_the_blend(db, tmp_path):
    start = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=40)
    for day in range(12):
        ticker, price = _store_forecast(db, tmp_path, start + timedelta(days=day))
    index = pd.date_range(start.date(), periods=41, tz="UTC")
    bars = pd.DataFrame({"Close": price * 1.10}, index=index)   # every outcome is UP

    config = SimpleNamespace(ml_label_threshold=0.005, signal_weights=SignalWeights())
    with patch.object(evaluator, "_fetch_history", return_value=bars), \
         patch.object(evaluator, "_maybe_retrain"):
        created = evaluator.check_and_evaluate(db, config)

    assert len(created) == 24
    assert {(a.xgb_direction, a.lstm_direction, a.rf_direction) for a in created} == {
        ("DOWN", "UP", "DOWN")}
    row = TickerWeightsRepository(db).get(ticker)
    assert row.lstm_blend > 0.25 and row.xgb_blend < 0.50 and row.rf_blend < 0.25

    # Running again on the same results must not push the weights further.
    before = (row.xgb_blend, row.lstm_blend, row.rf_blend, row.update_count)
    update_blend_weights(ticker, db)
    row = TickerWeightsRepository(db).get(ticker)
    assert (row.xgb_blend, row.lstm_blend, row.rf_blend, row.update_count) == before


def test_repeated_forecasts_of_one_bar_count_once(db, tmp_path):
    bar = datetime(2026, 1, 5)
    for _ in range(30):
        ticker, _price = _store_forecast(db, tmp_path, bar)
    for rec in db.query(PredictionRecord).all():
        db.add(AccuracyORM(
            prediction_id=rec.id, ticker=ticker, horizon_days=3, evaluated_at=bar,
            actual_price=1.0, predicted_direction="DOWN", actual_direction="UP",
            direction_correct=False, predicted_mid=1.0, price_error_pct=0.0,
            xgb_direction="DOWN", lstm_direction="UP", rf_direction="DOWN"))
    db.commit()
    update_blend_weights(ticker, db)
    assert TickerWeightsRepository(db).get(ticker) is None
