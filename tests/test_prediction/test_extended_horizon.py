"""The optional third (30-day) horizon, from prediction to scoring."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from analysis import analyze
from config import SignalWeights, load_config
from data.models import TickerReport
from prediction.statistical import StatisticalPredictor
from storage.orm_models import AccuracyORM, Base
from storage.repository import AccuracyRepository, PredictionRepository
from tests.test_analysis.conftest import make_enriched

DATA = make_enriched(n=120)
SCORE = analyze(DATA, SignalWeights())


def test_config_horizons(monkeypatch):
    config = replace(load_config(), forecast_short=3, forecast_long=7, forecast_extended=30)
    assert config.horizons == [3, 7, 30]
    assert replace(config, forecast_extended=0).horizons == [3, 7]


def test_statistical_band_widens_with_horizon():
    result = StatisticalPredictor().predict(DATA, SCORE, [3, 7, 30])
    widths = [f.high - f.low for f in result.forecasts]
    assert [f.horizon_days for f in result.forecasts] == [3, 7, 30]
    assert widths == sorted(widths) and widths[2] > widths[1] * 1.9


@pytest.mark.parametrize("trained, expected", [({3, 7, 30}, [3, 7, 30]), ({3, 7}, [3, 7])])
def test_missing_extended_model_keeps_other_forecasts(tmp_path, trained, expected):
    from prediction.ensemble_predictor import EnsemblePredictor
    pred = EnsemblePredictor(model_dir=tmp_path)
    proba = lambda data, h: np.array([0.1, 0.2, 0.7]) if h in trained else None
    with patch.object(pred, "_xgb_proba", side_effect=proba), \
         patch.object(pred, "_lstm_proba", side_effect=proba):
        result = pred.predict(DATA, SCORE, [3, 7, 30])
    assert result.model == "ensemble"
    assert [f.horizon_days for f in result.forecasts] == expected


def test_all_three_horizons_are_scored():
    from accuracy import evaluator
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    entry = now - timedelta(days=20)
    bars = pd.DataFrame({"Close": 200.0},
                        index=pd.date_range(entry.date(), periods=21, tz="UTC"))
    config = replace(load_config(), predictor_method="pooled")
    with Session(engine) as db, patch.object(evaluator, "_fetch_history", return_value=bars) as fetch:
        prediction = StatisticalPredictor().predict(DATA, SCORE, [3, 7, 30])
        repo = PredictionRepository(db)
        for days in (0, 20):   # one 20 days old, one 40 days old
            made = entry - timedelta(days=days)
            repo.store(TickerReport("TEST", "stock", SCORE, prediction, made, bar_at=made))
        evaluator.check_and_evaluate(db, config)
        scored = sorted((r.prediction_id, r.horizon_days) for r in db.query(AccuracyORM))
        assert scored == [(1, 3), (1, 7), (2, 3), (2, 7), (2, 30)]
        assert fetch.call_count == 1
        assert AccuracyRepository(db).summary("TEST", 30)["n_evaluated"] == 1


def test_old_database_gains_the_new_columns(tmp_path):
    from storage.session import _migrate
    url = f"sqlite:///{tmp_path / 'old.db'}"
    engine = create_engine(url)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        for col in ("extended_horizon", "extended_mid", "bar_at"):
            conn.execute(text(f"ALTER TABLE predictions DROP COLUMN {col}"))
    _migrate(engine, url)
    with engine.connect() as conn:
        cols = {r[1] for r in conn.execute(text("PRAGMA table_info(predictions)"))}
    assert {"extended_horizon", "extended_mid", "bar_at"} <= cols


def test_long_horizons_need_more_independent_evidence():
    from prediction.pooled import beats_baseline
    dates = pd.date_range("2024-01-01", periods=60)
    baseline = np.zeros(60)
    correct = np.zeros(60)
    correct[:30] = 1   # one good month: several good weeks, but a single 30-day outcome
    assert beats_baseline(correct, baseline, dates, horizon=7)
    assert not beats_baseline(correct, baseline, dates, horizon=30)


def test_trend_is_not_projected_a_full_month():
    result = StatisticalPredictor().predict(DATA, SCORE, [3, 7, 30])
    assert result.short_forecast.mid < result.long_forecast.mid
    assert result.extended_forecast.mid == result.long_forecast.mid


@pytest.mark.parametrize("name", ["trainer.XGBoostTrainer", "rf_trainer.RandomForestTrainer"])
def test_features_do_not_need_sentiment_columns(tmp_path, name):
    """The scheduled refresh has no sentiment columns; the models must still be used."""
    import importlib
    module, cls = name.split(".")
    trainer = getattr(importlib.import_module(f"prediction.{module}"), cls)(tmp_path, 3)
    plain = DATA.df.drop(columns=["sentiment_score", "sentiment_velocity",
                                  "bullish_ratio", "engagement_score"])
    np.testing.assert_array_equal(
        trainer.extract_features(replace(DATA, df=plain)), trainer.extract_features(DATA))
    assert trainer.extract_features(replace(DATA, df=plain.drop(columns="rsi_14"))) is None


def test_tiny_prices_are_not_rounded_to_zero():
    price_columns = ["open", "high", "low", "close", "atr_14"]
    df = DATA.df.assign(**{c: DATA.df[c] * 1e-7 for c in price_columns})
    result = StatisticalPredictor().predict(replace(DATA, df=df), SCORE, [3, 7, 30])
    assert result.current_price == pytest.approx(1.5e-5)
    assert all(0 < f.low < f.mid < f.high for f in result.forecasts)
