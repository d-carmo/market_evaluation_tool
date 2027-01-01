"""Predictor backed by the shared model, plus the confidence gate on actions."""
from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import numpy as np

from data.models import CompositeScore, EnrichedData, PredictionResult, PriceForecast
from prediction.base import AbstractPredictor, round_price
from prediction.pooled import PooledModel, PooledTrainer, latest_features, load_context
from prediction.pooled_features import asset_group
from prediction.statistical import StatisticalPredictor

logger = logging.getLogger(__name__)

_DIRECTIONS = ("DOWN", "FLAT", "UP")
_ACTIONS = {"UP": "BUY", "DOWN": "SELL"}


class PooledPredictor(AbstractPredictor):
    """Direction and confidence from the shared model, price bands from ATR.

    Falls back to StatisticalPredictor when a model or fresh market context is missing.
    Models are loaded once per instance.
    """

    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = Path(model_dir or ".models")
        self._models: dict[tuple[str, int], PooledModel | None] = {}
        self._context = load_context(self._model_dir)

    def predict(
        self, data: EnrichedData, score: CompositeScore, horizons: list[int]
    ) -> PredictionResult:
        features = None if self._context is None else latest_features(data, self._context)
        models = [self._model(asset_group(data.market_type), h) for h in horizons]
        if len(models) > 2 and models[2] is None:
            models = models[:2]   # extended model not trained yet
        if features is None or any(m is None for m in models):
            logger.warning("%s: no pooled model or fresh context — using statistical", data.ticker)
            return StatisticalPredictor().predict(data, score, horizons)
        probas = [m.predict_proba(features)[0] for m in models]
        return pooled_result(data, score, models, probas)

    def _model(self, group: str, horizon: int) -> PooledModel | None:
        if (group, horizon) not in self._models:
            self._models[group, horizon] = PooledTrainer(self._model_dir, horizon, group=group).load()
        return self._models[group, horizon]


def pooled_result(
    data: EnrichedData, score: CompositeScore, models: list[PooledModel], probas: list[np.ndarray]
) -> PredictionResult:
    """Combine shared-model probabilities with statistical price bands."""
    horizons = [m.report.horizon for m in models]
    base = StatisticalPredictor().predict(data, score, horizons)
    forecasts = [
        _forecast(band, base.current_price, model, proba)
        for band, model, proba in zip(base.forecasts, models, probas)
    ]
    return replace(
        base, short_forecast=forecasts[0], long_forecast=forecasts[1],
        extended_forecast=forecasts[2] if len(forecasts) > 2 else None, model="pooled")


def _forecast(
    band: PriceForecast, current: float, model: PooledModel, proba: np.ndarray
) -> PriceForecast:
    direction = _DIRECTIONS[int(proba.argmax())]
    confidence = float(proba.max())

    # Keep the projected price consistent with the predicted direction.
    upper, lower = current * (1 + model.report.threshold), current * (1 - model.report.threshold)
    if direction == "UP":
        mid = max(band.mid, upper)
    elif direction == "DOWN":
        mid = min(band.mid, lower)
    else:
        mid = min(max(band.mid, lower), upper)
    half = (band.high - band.low) / 2

    return replace(
        band,
        low=round_price(max(mid - half, current * 0.01)),
        mid=round_price(mid),
        high=round_price(mid + half),
        direction=direction,
        confidence=confidence,
        high_confidence=confidence >= model.report.min_confidence,
    )


def apply_confidence_gate(score: CompositeScore, prediction: PredictionResult) -> CompositeScore:
    """Set the action from high-confidence forecasts; HOLD when there are none.

    The action covers the short and long horizons only; the extended forecast carries
    its own high_confidence flag. Horizons that disagree also give HOLD. Predictions from models without a
    validated confidence level (high_confidence is None) keep the rule-based action.
    """
    forecasts = (prediction.short_forecast, prediction.long_forecast)
    if any(f.high_confidence is None for f in forecasts):
        return score

    signals = [f for f in forecasts if f.high_confidence and f.direction in _ACTIONS]
    if len({f.direction for f in signals}) != 1:
        return replace(score, action="HOLD")
    return replace(
        score,
        action=_ACTIONS[signals[0].direction],
        confidence=max(f.confidence for f in signals),
    )
