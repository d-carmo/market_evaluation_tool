"""FastAPI application factory with APScheduler background job."""
from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import AsyncGenerator

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from api import ticker_setup
from api.limiter import limiter
from api.routes import accuracy, analysis, brief, news, predictions, strategies, suggestions, tickers
from config import AppConfig, load_config
from storage.session import init_db, get_session
from storage.repository import TickerRepository

logger = logging.getLogger(__name__)

_scheduler: BackgroundScheduler | None = None


def _get_tickers(config: AppConfig) -> dict[str, str]:
    """Fetch active tickers from the database."""
    db = next(get_session())
    try:
        return TickerRepository(db).get_all_active()
    finally:
        db.close()


def _accuracy_job(config: AppConfig) -> None:
    """Background job: evaluate past-horizon predictions."""
    db = next(get_session())
    try:
        from accuracy import check_and_evaluate
        created = check_and_evaluate(db, config)
        if created:
            logger.info("Background accuracy job: evaluated %d record(s)", len(created))
    except Exception as exc:
        logger.error("Accuracy evaluation job failed: %s", exc)
    finally:
        db.close()


def _analysis_refresh_job(config: AppConfig) -> None:
    """Background job: re-run the full analysis pipeline for all active tickers."""
    from data import fetch_all
    from data.cache import DataCache
    from features import build_features_all
    from analysis import analyze_all, get_ticker_weights
    from prediction import PredictorSet
    from prediction.labels import last_bar_date
    from prediction.pooled_predictor import apply_confidence_gate
    from data.models import TickerReport
    from storage.repository import PredictionRepository

    tickers = _get_tickers(config)
    if not tickers:
        logger.warning("Analysis refresh: no active tickers in database")
        return

    logger.info("Scheduled analysis refresh started (%d tickers)", len(tickers))
    cache = DataCache(Path(".cache"), config.cache_ttl_hours)

    try:
        market_data = fetch_all(tickers, config.history, cache, config.max_fetch_workers)
    except Exception as exc:
        logger.error("Analysis refresh: data fetch failed: %s", exc)
        return

    try:
        enriched = build_features_all(market_data, max_workers=config.max_compute_workers)
    except Exception as exc:
        logger.error("Analysis refresh: feature engineering failed: %s", exc)
        return

    db = next(get_session())
    stored = 0
    try:
        weights = {t: get_ticker_weights(t, db, config.signal_weights) for t in enriched}
        scores = analyze_all(enriched, weights, max_workers=config.max_compute_workers)
        predictors = PredictorSet(config, db)
        predictors.prepare(enriched)
        pred_repo = PredictionRepository(db)
        for ticker, score in scores.items():
            if ticker not in enriched:
                continue
            try:
                prediction = predictors.predict(enriched[ticker], score)
                report = TickerReport(
                    ticker=ticker,
                    market_type=enriched[ticker].market_type,
                    score=apply_confidence_gate(score, prediction),
                    prediction=prediction,
                    generated_at=datetime.now(timezone.utc),
                    bar_at=last_bar_date(enriched[ticker]),
                )
                pred_repo.store(report, json.dumps({s.name: s.value for s in score.signals}))
                stored += 1
            except Exception as exc:
                logger.warning("Analysis refresh: prediction failed for %s: %s", ticker, exc)
    except Exception as exc:
        logger.error("Analysis refresh: storage failed: %s", exc)
    finally:
        db.close()

    logger.info("Scheduled analysis refresh complete: stored %d prediction(s)", stored)

    # Evaluate any predictions that have now passed their horizon
    db2 = next(get_session())
    try:
        from accuracy import check_and_evaluate
        created = check_and_evaluate(db2, config)
        if created:
            logger.info("Analysis refresh: evaluated %d accuracy record(s)", len(created))
    except Exception as exc:
        logger.warning("Analysis refresh: accuracy evaluation failed: %s", exc)
    finally:
        db2.close()


def _analysts_job(config: AppConfig) -> None:
    """Background job: save today's analyst forecasts, whose history cannot be fetched later."""
    from data.analysts import save_analysts
    from suggestions import load_universe
    try:
        added = save_analysts(sorted(load_universe()), Path(config.analysts_db))
        logger.info("Analysts: added %d forecasts and %d rating changes",
                    added["estimates"], added["ratings"])
    except Exception as exc:
        logger.error("Saving analyst forecasts failed: %s", exc)


def _next_analysis(config: AppConfig) -> datetime:
    """When the forecasts are due: soon after a start, unless they are still recent.

    Without this the interval would begin again at every restart and might never pass.
    """
    from storage.repository import PredictionRepository
    soon = datetime.now().astimezone() + timedelta(minutes=1)
    active = _get_tickers(config)
    db = next(get_session())
    try:
        made = {p.ticker: p.generated_at for p in PredictionRepository(db).get_all_latest()}
    finally:
        db.close()
    if not active or not set(active) <= set(made):
        return soon
    oldest = min(made[t] for t in active).replace(tzinfo=timezone.utc)
    return max(soon, oldest + timedelta(hours=config.analysis_refresh_hours))


def _initial_train_job(config: AppConfig) -> None:
    """Train any missing models on startup, then prepare tickers that were never tested."""
    from data import fetch_all
    from data.cache import DataCache
    from features import build_features

    tickers = _get_tickers(config)
    if not tickers:
        return
    cache = DataCache(Path(".cache"), config.cache_ttl_hours)
    try:
        market_data = fetch_all(tickers, config.history, cache, config.max_fetch_workers)
        if config.pooled_groups:
            ticker_setup.train_shared(config, cache)
        for ticker, market_type in tickers.items():
            if ticker not in market_data or config.method_for(market_type) == "pooled":
                continue
            try:
                enriched = build_features(market_data[ticker])
            except Exception as exc:
                logger.warning("Startup training: features failed for %s: %s", ticker, exc)
                continue
            ticker_setup.train_own(config, ticker, enriched)
    except ticker_setup._Stopped:
        return
    except Exception as exc:
        logger.warning("Startup training failed: %s", exc)
    ticker_setup.start_unfinished(config)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    global _scheduler

    config = load_config()

    if not os.getenv("API_TOKEN"):
        logger.warning(
            "API_TOKEN is not set — running in open/dev mode. "
            "Set API_TOKEN in .env before exposing this service externally."
        )

    init_db(config.db_path)
    logger.info("Database initialised")

    # Seed tickers from ticker.cfg on first run
    db = next(get_session())
    try:
        repo = TickerRepository(db)
        if repo.count() == 0:
            added = repo.seed_from_file("ticker.cfg")
            logger.info("Seeded %d ticker(s) from ticker.cfg", added)
    finally:
        db.close()

    _scheduler = BackgroundScheduler(daemon=True)
    _scheduler.add_job(
        partial(_accuracy_job, config),
        trigger="interval",
        hours=config.accuracy_check_interval_hours,
        id="accuracy_eval",
        replace_existing=True,
        max_instances=1,
        misfire_grace_time=3600,
    )
    _scheduler.add_job(
        partial(_analysis_refresh_job, config),
        trigger="interval",
        hours=config.analysis_refresh_hours,
        next_run_time=_next_analysis(config),
        id="analysis_refresh",
        replace_existing=True,
        max_instances=1,
        misfire_grace_time=3600,
    )
    _scheduler.add_job(
        partial(_initial_train_job, config),
        trigger="date",
        id="initial_train",
    )
    _scheduler.add_job(
        partial(suggestions.run_update, config),      # picks and their reasons follow every price refresh
        trigger="interval",
        hours=config.analysis_refresh_hours,
        next_run_time=datetime.now() + timedelta(minutes=5),   # after startup training
        id="suggestions",
        max_instances=1,
        misfire_grace_time=3600,
    )
    _scheduler.add_job(
        partial(_analysts_job, config),
        trigger="interval",
        hours=24,
        next_run_time=datetime.now() + timedelta(minutes=15),   # skips tickers saved today
        id="analysts",
        max_instances=1,
        misfire_grace_time=3600,
    )
    _scheduler.start()
    logger.info(
        "Scheduler started (analysis refresh every %dh, accuracy check every %dh)",
        config.analysis_refresh_hours,
        config.accuracy_check_interval_hours,
    )

    yield

    ticker_setup.shutdown()
    _scheduler.shutdown(wait=False)
    logger.info("Scheduler stopped")

    from data.fetchers.bloomberg import BloombergFetcher
    BloombergFetcher.close_session()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Market Evaluation Tool",
        description="ML-backed market analysis, forecasting, and accuracy tracking",
        version="2.0.0",
        lifespan=lifespan,
    )

    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    raw_origins = os.getenv("CORS_ORIGINS", "http://localhost:8501")
    allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    app.include_router(tickers.router)
    app.include_router(analysis.router)
    app.include_router(predictions.router)
    app.include_router(accuracy.router)
    app.include_router(suggestions.router)
    app.include_router(strategies.router)
    app.include_router(news.router)
    app.include_router(brief.router)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    return app
