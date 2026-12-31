"""Per-ticker weights for the indicator signals and the blended models.

Both are recomputed from the latest scored forecasts after each evaluation, stored in the
`ticker_weights` table and used instead of the global defaults. They are never nudged from
their previous value, so the same results cannot count twice.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict

from sqlalchemy.orm import Session

from config import SignalWeights

logger = logging.getLogger(__name__)

_MIN_WEIGHT    = 0.05
_MIN_SAMPLES   = 10   # fewest votes before results change a weight
_PRIOR_VOTES   = 100  # votes needed before results count as much as the defaults

# Blend weights for XGBoost / LSTM / random forest before any evidence
DEFAULT_BLEND  = (0.50, 0.25, 0.25)

# Maps signal name (as produced by analysis/signals.py) → SignalWeights field name
_SIGNAL_TO_KEY: dict[str, str] = {
    "rsi":          "rsi",
    "macd_cross":   "macd",
    "bb_position":  "bb",
    "ma_cross":     "trend",
    "volume_trend": "volume",
    "stoch":        "stoch",
    "sentiment":    "sentiment",
}

_DIR_TO_INT: dict[str, int] = {"UP": 1, "DOWN": -1, "FLAT": 0}


def compute_signal_weights(
    defaults: dict[str, float],
    votes: list[tuple[dict[str, int], str]],
    min_samples: int = _MIN_SAMPLES,
) -> dict[str, float]:
    """Return signal weights from (signal_votes, actual_direction) pairs.

    Each weight is its default scaled by how often the signal was right: unchanged at 50%,
    up to double at 100%, down to almost nothing at 0%, and closer to the default when there
    are few votes. Weights depend only on the votes, so running this again on the same
    results changes nothing. Neutral signals and FLAT outcomes say nothing and are skipped.
    """
    weights = dict(defaults)
    for name, key in _SIGNAL_TO_KEY.items():
        right = [s[name] == _DIR_TO_INT[actual] for s, actual in votes
                 if s.get(name) and _DIR_TO_INT.get(actual)]
        if len(right) < min_samples:
            continue
        trust = len(right) / (len(right) + _PRIOR_VOTES)
        lead = (sum(right) / len(right) - 0.5) * 2       # -1 always wrong, +1 always right
        weights[key] = round(max(_MIN_WEIGHT, defaults[key] * (1 + trust * lead)), 4)
    return weights


def compute_blend_weights(
    votes: list[tuple[str | None, str | None, str | None, str]],
    min_samples: int = _MIN_SAMPLES,
) -> tuple[float, float, float] | None:
    """Return (xgb, lstm, rf) weights from (xgb_dir, lstm_dir, rf_dir, actual_dir) votes.

    Weights are the defaults scaled by each model's accuracy, then pulled back towards
    the defaults when there are few votes. They depend only on the votes, so running this
    again on the same results changes nothing, and equally accurate models keep the
    defaults. Models are compared on the same forecasts only. A model with no votes (e.g.
    no random forest) keeps its default share. None if there is too little to compare.
    """
    present = [i for i in range(3) if sum(v[i] is not None for v in votes) >= min_samples]
    shared = [v for v in votes if all(v[i] is not None for i in present)]
    if len(present) < 2 or len(shared) < min_samples:
        return None

    accuracy = {i: sum(v[i] == v[3] for v in shared) / len(shared) for i in present}
    scaled = {i: DEFAULT_BLEND[i] * accuracy[i] for i in present}
    if sum(scaled.values()) == 0:
        return None

    trust = len(shared) / (len(shared) + _PRIOR_VOTES)
    share = sum(DEFAULT_BLEND[i] for i in present)
    weights = list(DEFAULT_BLEND)
    for i in present:
        target = share * scaled[i] / sum(scaled.values())
        weights[i] += trust * (target - weights[i])
    return tuple(round(w, 4) for w in weights)


def update_blend_weights(ticker: str, db: Session, limit: int = 200) -> None:
    """Recompute and store a ticker's blend weights from its latest scored forecasts.

    Repeated forecasts from the same price bar count once (the newest).
    """
    from storage.orm_models import AccuracyORM, PredictionRecord
    from storage.repository import TickerWeightsRepository

    rows = (
        db.query(AccuracyORM, PredictionRecord)
        .join(PredictionRecord, AccuracyORM.prediction_id == PredictionRecord.id)
        .filter(AccuracyORM.ticker == ticker)
        .filter(AccuracyORM.xgb_direction.isnot(None) | AccuracyORM.lstm_direction.isnot(None)
                | AccuracyORM.rf_direction.isnot(None))
        .order_by(PredictionRecord.generated_at.desc())
        .limit(limit * 5)   # leaves room for repeats
        .all()
    )
    votes: dict[tuple, tuple] = {}
    for acc, pred in rows:
        bar = (pred.bar_at or pred.generated_at).date()
        votes.setdefault((bar, acc.horizon_days), (
            acc.xgb_direction, acc.lstm_direction, acc.rf_direction, acc.actual_direction))

    weights = compute_blend_weights(list(votes.values())[:limit])
    if weights is None:
        return
    repo = TickerWeightsRepository(db)
    row = repo.get(ticker)
    current = (row.xgb_blend, row.lstm_blend, row.rf_blend) if row else DEFAULT_BLEND
    if max(abs(a - b) for a, b in zip(weights, current)) <= 0.001:
        return
    repo.upsert(ticker, dict(zip(("xgb_blend", "lstm_blend", "rf_blend"), weights)))
    logger.info("update_blend_weights(%s): xgb/lstm/rf %s -> %s", ticker, current, weights)


def update_signal_weights(ticker: str, db: Session, global_weights: SignalWeights,
                          limit: int = 500) -> None:
    """Recompute and store a ticker's signal weights from its latest scored forecasts.

    Repeated forecasts from the same price bar count once (the newest).
    """
    from storage.orm_models import AccuracyORM, PredictionRecord
    from storage.repository import TickerWeightsRepository

    rows = (
        db.query(AccuracyORM, PredictionRecord)
        .join(PredictionRecord, AccuracyORM.prediction_id == PredictionRecord.id)
        .filter(AccuracyORM.ticker == ticker)
        .filter(PredictionRecord.signals_json.isnot(None))
        .order_by(PredictionRecord.generated_at.desc())
        .limit(limit * 5)   # leaves room for repeats
        .all()
    )
    votes: dict[tuple, tuple] = {}
    for acc, pred in rows:
        bar = (pred.bar_at or pred.generated_at).date()
        votes.setdefault((bar, acc.horizon_days), (json.loads(pred.signals_json), acc.actual_direction))

    defaults = asdict(global_weights)
    weights = compute_signal_weights(defaults, list(votes.values())[:limit])
    repo = TickerWeightsRepository(db)
    row = repo.get(ticker)
    current = {k: getattr(row, k) for k in weights} if row else defaults
    if all(abs(weights[k] - current[k]) <= 0.001 for k in weights):
        return
    repo.upsert(ticker, weights)
    logger.info("update_signal_weights(%s): %s", ticker, weights)
