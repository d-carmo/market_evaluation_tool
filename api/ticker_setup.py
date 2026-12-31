"""Prepares a newly added ticker in the background: models, first forecast, past test.

Tickers are prepared one at a time. The test on past prices runs `training.py` as a separate
process, so it can be stopped and cannot disturb the API's own database connection. A ticker
whose preparation was interrupted is picked up again when the API starts.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from sqlalchemy.orm import Session

from config import AppConfig
from storage.orm_models import AccuracyORM, PredictionRecord, TickerRecord
from storage.repository import PredictionRepository, TickerRepository
from storage.session import get_session

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent.parent
_THREADS = 4               # leaves room for the API and the dashboard
_HISTORY_TIMEOUT = 3600    # seconds


@dataclass
class SetupStatus:
    symbol: str
    state: str     # "waiting" | "running" | "done" | "failed"
    message: str


class _Stopped(Exception):
    """The API is shutting down or the ticker was removed."""


_statuses: dict[str, SetupStatus] = {}
_lock = threading.Lock()
_stop = threading.Event()
_pool: ThreadPoolExecutor | None = None
_process: subprocess.Popen | None = None


def statuses() -> list[SetupStatus]:
    """Every preparation since the API started, oldest first."""
    with _lock:
        return list(_statuses.values())


def start(symbol: str, config: AppConfig) -> None:
    """Queue a ticker, unless it is already waiting or running."""
    global _pool
    with _lock:
        current = _statuses.get(symbol)
        if current and current.state in ("waiting", "running"):
            return
        _statuses.pop(symbol, None)
        _statuses[symbol] = SetupStatus(symbol, "waiting", "Waiting to start")
        if _pool is None:
            _stop.clear()
            _pool = ThreadPoolExecutor(1, thread_name_prefix="ticker-setup")
        _pool.submit(_run, symbol, config)


def start_unfinished(config: AppConfig) -> None:
    """Queue every active ticker that has no test on past prices yet."""
    db = next(get_session())
    try:
        symbols = [s for s in sorted(TickerRepository(db).get_all_active()) if not has_history(db, s)]
    finally:
        db.close()
    for symbol in symbols:
        start(symbol, config)


def shutdown() -> None:
    """Stop the running preparation; it starts again with the API."""
    global _pool
    _stop.set()
    with _lock:
        pool, _pool = _pool, None
        if _process is not None:
            _process.terminate()
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


def has_history(db: Session, symbol: str) -> bool:
    """Whether forecasts from before the ticker was added are stored."""
    added = db.query(TickerRecord.created_at).filter_by(symbol=symbol).scalar()
    return added is not None and db.query(PredictionRecord.id).filter(
        PredictionRecord.ticker == symbol,
        PredictionRecord.generated_at < added - timedelta(days=1),
    ).first() is not None


def _run(symbol: str, config: AppConfig) -> None:
    def report(state: str, message: str) -> None:
        with _lock:
            _statuses[symbol] = SetupStatus(symbol, state, message)

    try:
        _prepare(symbol, config, report)
    except _Stopped:
        with _lock:
            _statuses.pop(symbol, None)
    except Exception as exc:
        logger.error("Setup of %s failed: %s", symbol, exc)
        report("failed", "Something went wrong; the API log has the details")


def _prepare(symbol: str, config: AppConfig, report) -> None:
    from data import fetch_all
    from data.cache import DataCache
    from features import build_features

    market_type = _active(symbol)
    cache = DataCache(Path(".cache"), config.cache_ttl_hours)
    report("running", "Step 1 of 3: downloading prices and training the models")
    data = fetch_all({symbol: market_type}, config.history, cache, 1)
    if symbol not in data:
        report("failed", "No price data found. Check the symbol; if it is wrong, remove it")
        return
    if config.method_for(market_type) == "pooled":
        train_shared(config, cache)
    else:
        train_own(config, symbol, build_features(data[symbol]))

    _active(symbol)
    report("running", "Step 2 of 3: making the first forecast")
    _forecast(symbol, config)

    _active(symbol)
    db = next(get_session())
    try:
        tested = has_history(db, symbol)
    finally:
        db.close()
    if not tested:
        report("running", "Step 3 of 3: testing on past prices (takes a few minutes)")
        _test_on_history(symbol)
    db = next(get_session())
    try:
        scored = db.query(AccuracyORM).filter_by(ticker=symbol).count()
    finally:
        db.close()
    if scored:
        report("done", f"Ready: {scored:,} past forecasts scored")
    else:
        report("done", "Forecasts are ready, but there are too few past prices to test them")
    logger.info("Setup of %s finished: %d scored forecast(s)", symbol, scored)


def _active(symbol: str) -> str:
    """The ticker's market type; raises _Stopped if there is no reason to go on."""
    db = next(get_session())
    try:
        market_type = TickerRepository(db).get_all_active().get(symbol)
    finally:
        db.close()
    if _stop.is_set() or market_type is None:
        raise _Stopped
    return market_type


def _forecast(symbol: str, config: AppConfig) -> None:
    from api.routes.analysis import _run_single
    db = next(get_session())
    try:
        report = _run_single(symbol, config, db)
        PredictionRepository(db).store(
            report, json.dumps({s.name: s.value for s in report.score.signals}))
    finally:
        db.close()


def _test_on_history(symbol: str) -> None:
    """Walk through past prices with models that only know what came before."""
    global _process
    with tempfile.TemporaryDirectory(prefix="ticker_setup_") as models:
        command = [sys.executable, str(_ROOT / "training.py"), "--only", symbol, "--save-to-db",
                   "--threads", str(_THREADS), "--model-dir", models]
        with _lock:
            if _stop.is_set():
                raise _Stopped
            _process = subprocess.Popen(
                command, cwd=_ROOT, env={**os.environ, "OMP_NUM_THREADS": str(_THREADS)},
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            process = _process
        try:
            output, _ = process.communicate(timeout=_HISTORY_TIMEOUT)
        except subprocess.TimeoutExpired:
            process.kill()
            output, _ = process.communicate()
        finally:
            with _lock:
                _process = None
    if _stop.is_set():
        raise _Stopped
    if process.returncode != 0:
        raise RuntimeError(f"training.py ended with code {process.returncode}: {output[-1500:]}")


# ── Model training, also used when the API starts ─────────────────────────────

def train_shared(config: AppConfig, cache) -> None:
    """Train the shared models that are missing or old, on every active ticker."""
    from data import fetch_all
    from features import build_features_all
    from prediction import PredictorSet

    db = next(get_session())
    try:
        tickers = TickerRepository(db).get_all_active()
    finally:
        db.close()
    market_data = fetch_all(tickers, config.history, cache, config.max_fetch_workers)
    ready = PredictorSet(config).prepare(
        build_features_all(market_data, max_workers=config.max_compute_workers))
    logger.info("Shared models ready: %s", ready)


def train_own(config: AppConfig, ticker: str, enriched) -> None:
    """Train whichever of a ticker's own models do not exist yet."""
    from prediction.lstm_trainer import LSTMTrainer
    from prediction.rf_trainer import RandomForestTrainer
    from prediction.trainer import XGBoostTrainer, _safe_ticker_slug

    folder, slug = Path(config.model_dir), _safe_ticker_slug(ticker)
    for horizon in config.horizons:
        for name, trainer, ending in (("XGBoost", XGBoostTrainer, ".json"),
                                      ("RF", RandomForestTrainer, "_rf.joblib"),
                                      ("LSTM", LSTMTrainer, "_lstm.pt")):
            if _stop.is_set():
                raise _Stopped
            if (folder / f"{slug}_{horizon}d{ending}").exists():
                continue
            try:
                ok = trainer(folder, horizon=horizon,
                             label_threshold=config.ml_label_threshold).train_and_save(enriched)
                logger.info("Trained %s %s h=%dd: %s", name, ticker, horizon, "ok" if ok else "failed")
            except Exception as exc:
                logger.warning("Training %s failed for %s h=%dd: %s", name, ticker, horizon, exc)
