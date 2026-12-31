"""Background preparation of newly added tickers."""
import threading
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api import ticker_setup
from storage.orm_models import AccuracyORM, Base, PredictionRecord
from storage.repository import TickerRepository

CONFIG = SimpleNamespace(cache_ttl_hours=1, history=100, method_for=lambda market_type: "rf_ensemble")


@pytest.fixture
def db(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    make = sessionmaker(bind=engine)
    monkeypatch.setattr(ticker_setup, "get_session", lambda: iter([make()]))
    ticker_setup._statuses.clear()
    ticker_setup._stop.clear()
    yield make()
    ticker_setup.shutdown()
    ticker_setup._statuses.clear()


def _store_forecast(db, ticker: str, made: datetime) -> None:
    record = PredictionRecord(
        ticker=ticker, market_type="stock", generated_at=made, model_used="ml", current_price=1.0,
        short_horizon=3, short_low=1, short_mid=1, short_high=1, short_direction="UP", short_confidence=0.5,
        long_horizon=7, long_low=1, long_mid=1, long_high=1, long_direction="UP", long_confidence=0.5,
        composite_score=0, action="HOLD", score_confidence=0.5)
    db.add(record)
    db.flush()
    db.add(AccuracyORM(prediction_id=record.id, ticker=ticker, horizon_days=3, evaluated_at=made,
                       actual_price=1.0, predicted_direction="UP", actual_direction="UP",
                       direction_correct=True, predicted_mid=1.0, price_error_pct=0.0))
    db.commit()


@pytest.fixture
def steps(db, monkeypatch):
    """Replaces the slow work; returns what was done, in order."""
    done = []
    monkeypatch.setattr("data.fetch_all", lambda tickers, *a: {t: t for t in tickers if t != "WRONG"})
    monkeypatch.setattr("features.build_features", lambda data: data)
    monkeypatch.setattr(ticker_setup, "train_own", lambda config, t, data: done.append(("train", t)))
    monkeypatch.setattr(ticker_setup, "_forecast", lambda t, config: done.append(("forecast", t)))

    def test_on_history(ticker):
        done.append(("history", ticker))
        _store_forecast(db, ticker, datetime(2024, 1, 2))
    monkeypatch.setattr(ticker_setup, "_test_on_history", test_on_history)
    return done


def _finish() -> dict:
    ticker_setup._pool.submit(lambda: None).result(timeout=10)
    return {s.symbol: (s.state, s.message) for s in ticker_setup.statuses()}


def test_new_ticker_is_trained_forecast_and_tested(db, steps):
    TickerRepository(db).add("MRNA")
    ticker_setup.start("MRNA", CONFIG)
    assert _finish()["MRNA"] == ("done", "Ready: 1 past forecasts scored")
    assert steps == [("train", "MRNA"), ("forecast", "MRNA"), ("history", "MRNA")]


def test_unknown_symbol_is_reported(db, steps):
    TickerRepository(db).add("WRONG")
    ticker_setup.start("WRONG", CONFIG)
    state, message = _finish()["WRONG"]
    assert state == "failed" and "No price data" in message
    assert steps == []


def test_removed_ticker_is_dropped(db, steps):
    ticker_setup.start("GONE", CONFIG)
    assert _finish() == {} and steps == []


def test_a_running_setup_is_not_queued_twice(db, monkeypatch):
    release, runs = threading.Event(), []
    monkeypatch.setattr(ticker_setup, "_prepare", lambda s, *a: (runs.append(s), release.wait(10)))
    ticker_setup.start("MRNA", CONFIG)
    ticker_setup.start("MRNA", CONFIG)
    release.set()
    _finish()
    assert runs == ["MRNA"]


def test_only_untested_tickers_resume_at_startup(db, monkeypatch):
    for symbol in ("OLD", "NEW"):
        TickerRepository(db).add(symbol)
    _store_forecast(db, "OLD", datetime.now() - timedelta(days=900))
    _store_forecast(db, "NEW", datetime.now())         # an ordinary forecast is not a test
    queued = []
    monkeypatch.setattr(ticker_setup, "start", lambda symbol, config: queued.append(symbol))
    ticker_setup.start_unfinished(CONFIG)
    assert queued == ["NEW"]


def test_adding_through_the_api_starts_the_setup(db, monkeypatch):
    from api.app import create_app
    from api.dependencies import get_config, get_db, verify_api_key
    app = create_app()
    app.dependency_overrides = {get_db: lambda: db, get_config: lambda: CONFIG, verify_api_key: lambda: None}
    started = []
    monkeypatch.setattr(ticker_setup, "start", lambda symbol, config: started.append(symbol))
    client = TestClient(app)          # without its context manager: no scheduler
    assert client.post("/tickers/", json={"symbol": "MRNA"}).status_code == 201
    assert started == ["MRNA"]
    assert client.get("/tickers/setup").json() == []
