"""Accuracy evaluator: compares stored predictions against actual prices."""
from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import yfinance as yf
from sqlalchemy.orm import Session

from config import AppConfig
from data.cache import DataCache
from storage.orm_models import AccuracyORM, PredictionRecord
from storage.repository import AccuracyRepository, PredictionRepository

logger = logging.getLogger(__name__)


def _fetch_history(ticker: str, start: date):
    """Daily bars from `start` to now, adjusted for splits but not dividends."""
    try:
        return yf.Ticker(ticker).history(start=start.isoformat(), auto_adjust=False)
    except Exception as exc:
        logger.warning("Failed to fetch prices for %s: %s", ticker, exc)
        return None


def _outcome_price(bars, entry_day: date, target: date) -> float | None:
    """First finished close on or after `target`, in the units of the entry price.

    This is the training label rule. Splits after the entry date are undone, so a
    prediction scored months later is judged as it would have been at the time.
    Returns None while the bar does not exist yet; the caller retries later.
    """
    if bars is None or bars.empty:
        return None
    today = datetime.now(bars.index.tz or timezone.utc).date()
    for stamp, close in bars["Close"].dropna().sort_index().items():
        if target <= stamp.date() < today:
            return float(close) * _split_factor(bars, entry_day)
    return None


def _split_factor(bars, after: date) -> float:
    """Combined ratio of all splits after the given day (1.0 if none)."""
    if "Stock Splits" not in bars.columns:
        return 1.0
    splits = bars["Stock Splits"]
    later = [r for stamp, r in splits.items() if r > 0 and stamp.date() > after]
    return float(np.prod(later)) if later else 1.0


def _compute_direction(actual: float, entry: float, threshold: float = 0.005) -> str:
    if entry == 0:
        logger.warning("Cannot compute direction: entry price is zero")
        return "FLAT"
    fwd = (actual - entry) / entry
    if fwd > threshold:
        return "UP"
    if fwd < -threshold:
        return "DOWN"
    return "FLAT"


def check_and_evaluate(db: Session, config: AppConfig) -> list[AccuracyORM]:
    """Find predictions past their horizon, fetch actuals, store AccuracyORM rows."""
    pred_repo = PredictionRepository(db)
    acc_repo = AccuracyRepository(db)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    created = []

    candidates = pred_repo.get_unevaluated_past_horizon()
    if not candidates:
        logger.info("Accuracy evaluation: nothing to evaluate.")
        return []

    logger.info("Evaluating %d prediction(s)...", len(candidates))

    first_day: dict[str, date] = {}
    for rec in candidates:
        day = (rec.bar_at or rec.generated_at).date()
        first_day[rec.ticker] = min(day, first_day.get(rec.ticker, day))
    histories: dict[str, object] = {}

    for rec in candidates:
        gen = rec.generated_at
        evaluated_horizons = {a.horizon_days for a in rec.accuracy_records}
        votes = json.loads(rec.votes_json) if rec.votes_json else {}

        for horizon, pred_mid, pred_dir in [
            (rec.short_horizon, rec.short_mid, rec.short_direction),
            (rec.long_horizon, rec.long_mid, rec.long_direction),
            (rec.extended_horizon, rec.extended_mid, rec.extended_direction),
        ]:
            if horizon is None:
                continue   # no extended forecast on this record
            elapsed = (now - gen).days
            if elapsed < horizon or horizon in evaluated_horizons:
                continue

            # Count from the bar the forecast was based on, as training labels do.
            entry_day = (rec.bar_at or gen).date()
            if rec.ticker not in histories:
                histories[rec.ticker] = _fetch_history(rec.ticker, first_day[rec.ticker])
            actual_price = _outcome_price(
                histories[rec.ticker], entry_day, entry_day + timedelta(days=horizon))
            if actual_price is None:
                continue

            actual_dir = _compute_direction(actual_price, rec.current_price, config.ml_label_threshold)
            price_err = (actual_price - pred_mid) / pred_mid * 100 if pred_mid else 0.0

            acc = AccuracyORM(
                prediction_id=rec.id,
                ticker=rec.ticker,
                horizon_days=horizon,
                evaluated_at=now,
                actual_price=actual_price,
                predicted_direction=pred_dir,
                actual_direction=actual_dir,
                direction_correct=(pred_dir == actual_dir),
                predicted_mid=pred_mid,
                price_error_pct=price_err,
                model_used=rec.model_used,
                **{f"{name}_direction": direction
                   for name, direction in votes.get(str(horizon), {}).items()},
            )
            acc_repo.store(acc)
            created.append(acc)
            logger.info(
                "Evaluated %s h=%dd: predicted=%s actual=%s correct=%s err=%.1f%%",
                rec.ticker, horizon, pred_dir, actual_dir, pred_dir == actual_dir, price_err,
            )

    # Trigger retraining if threshold met
    _maybe_retrain(db, config, created)

    # Adjust per-ticker signal and blend weights based on accumulated accuracy data
    for ticker in {rec.ticker for rec in created}:
        try:
            from accuracy.weight_optimizer import update_blend_weights, update_signal_weights
            update_signal_weights(ticker, db, config.signal_weights)
            update_blend_weights(ticker, db)
        except Exception as exc:
            logger.warning("Weight optimization failed for %s: %s", ticker, exc)

    return created


def _maybe_retrain(db: Session, config: AppConfig, new_records: list[AccuracyORM]) -> None:
    """Trigger XGBoost retraining when enough new accuracy data exists."""
    from storage.repository import TickerRepository, _detect_market_type
    market_types = TickerRepository(db).get_all_active()
    from datetime import timezone
    from pathlib import Path
    from storage.repository import AccuracyRepository

    acc_repo = AccuracyRepository(db)
    seen: set[tuple[str, int]] = set()

    for rec in new_records:
        key = (rec.ticker, rec.horizon_days)
        if key in seen:
            continue
        seen.add(key)
        market_type = market_types.get(rec.ticker) or _detect_market_type(rec.ticker)
        if config.method_for(market_type) == "pooled":
            continue   # shared models are retrained on a schedule by the analysis refresh

        model_path = Path(config.model_dir) / f"{rec.ticker.replace('=','_')}_{rec.horizon_days}d.json"
        since = datetime.fromtimestamp(model_path.stat().st_mtime) if model_path.exists() else datetime.min
        count = acc_repo.count_since_mtime(rec.ticker, rec.horizon_days, since)

        if count >= config.retrain_min_records or not model_path.exists():
            logger.info("Triggering retrain for %s h=%dd (%d new records)", rec.ticker, rec.horizon_days, count)
            _retrain(rec.ticker, rec.horizon_days, db, config)


def _retrain(ticker: str, horizon: int, db: Session, config: AppConfig) -> None:
    """Retrain XGBoost, LSTM, and RF for one (ticker, horizon) pair."""
    from data.cache import DataCache
    from data import fetch_all
    from features import build_features
    from prediction.trainer import XGBoostTrainer

    cache = DataCache(Path(".cache"), config.cache_ttl_hours)
    from storage.repository import TickerRepository
    active_tickers = TickerRepository(db).get_all_active()
    market_data = fetch_all({ticker: active_tickers.get(ticker, "stock")},
                            config.history, cache, 1)

    if ticker not in market_data:
        logger.warning("Cannot retrain %s: no data in cache", ticker)
        return

    try:
        enriched = build_features(market_data[ticker])
    except Exception as exc:
        logger.warning("Feature engineering failed during retrain for %s: %s", ticker, exc)
        return

    # XGBoost retrain
    trainer = XGBoostTrainer(Path(config.model_dir), horizon=horizon, label_threshold=config.ml_label_threshold)
    trainer.train_and_save(enriched)

    # LSTM retrain (silently skips if torch is not installed)
    try:
        from prediction.lstm_trainer import LSTMTrainer
        LSTMTrainer(Path(config.model_dir), horizon=horizon,
                    label_threshold=config.ml_label_threshold).train_and_save(enriched)
    except Exception as exc:
        logger.debug("LSTM retrain skipped for %s h=%dd: %s", ticker, horizon, exc)

    # RF retrain
    try:
        from prediction.rf_trainer import RandomForestTrainer
        RandomForestTrainer(Path(config.model_dir), horizon=horizon,
                            label_threshold=config.ml_label_threshold).train_and_save(enriched)
    except Exception as exc:
        logger.debug("RF retrain skipped for %s h=%dd: %s", ticker, horizon, exc)
