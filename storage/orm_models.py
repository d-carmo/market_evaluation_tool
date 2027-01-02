from datetime import datetime

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, relationship

# Explicit lengths on all String columns so the schema is compatible with
# both SQLite (ignores lengths) and MySQL (requires them for indexed columns).


class Base(DeclarativeBase):
    pass


class TickerRecord(Base):
    __tablename__ = "tickers"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    symbol      = Column(String(20), unique=True, nullable=False, index=True)
    market_type = Column(String(20), nullable=False)   # stock | crypto | commodity
    active      = Column(Boolean, nullable=False, default=True)
    created_at  = Column(DateTime, nullable=False, default=datetime.utcnow)


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id               = Column(Integer, primary_key=True, autoincrement=True)
    ticker           = Column(String(20), nullable=False, index=True)
    market_type      = Column(String(20), nullable=False)
    generated_at     = Column(DateTime, nullable=False, default=datetime.utcnow)
    model_used       = Column(String(20), nullable=False)         # "statistical" | "ml"
    current_price    = Column(Float, nullable=False)
    # Short forecast
    short_horizon    = Column(Integer, nullable=False)
    short_low        = Column(Float, nullable=False)
    short_mid        = Column(Float, nullable=False)
    short_high       = Column(Float, nullable=False)
    short_direction  = Column(String(10), nullable=False)
    short_confidence = Column(Float, nullable=False)
    # Long forecast
    long_horizon     = Column(Integer, nullable=False)
    long_low         = Column(Float, nullable=False)
    long_mid         = Column(Float, nullable=False)
    long_high        = Column(Float, nullable=False)
    long_direction   = Column(String(10), nullable=False)
    long_confidence  = Column(Float, nullable=False)
    # Extended forecast (NULL when disabled, untrained, or stored before it existed)
    extended_horizon    = Column(Integer, nullable=True)
    extended_low        = Column(Float, nullable=True)
    extended_mid        = Column(Float, nullable=True)
    extended_high       = Column(Float, nullable=True)
    extended_direction  = Column(String(10), nullable=True)
    extended_confidence = Column(Float, nullable=True)
    # Tested chance of a higher price (NULL when stored before it existed)
    short_chance_up     = Column(Float, nullable=True)
    long_chance_up      = Column(Float, nullable=True)
    extended_chance_up  = Column(Float, nullable=True)
    # Score snapshot
    composite_score  = Column(Float, nullable=False)
    action           = Column(String(20), nullable=False)
    score_confidence = Column(Float, nullable=False)
    # JSON snapshot of signal votes at prediction time: {"rsi": 1, "macd_cross": -1, ...}
    signals_json     = Column(Text, nullable=True)
    # What each blended model said, by horizon: {"3": {"xgb": "UP", "lstm": "FLAT"}, ...}
    votes_json       = Column(Text, nullable=True)
    # Date of the last price bar used; horizons are counted from here
    bar_at           = Column(DateTime, nullable=True)

    accuracy_records = relationship("AccuracyORM", back_populates="prediction", cascade="all, delete-orphan")

    __table_args__ = (
        Index("ix_pred_ticker_generated", "ticker", "generated_at"),
    )


class AccuracyORM(Base):
    __tablename__ = "accuracy_records"

    id                  = Column(Integer, primary_key=True, autoincrement=True)
    prediction_id       = Column(Integer, ForeignKey("predictions.id"), nullable=False, index=True)
    ticker              = Column(String(20), nullable=False, index=True)
    horizon_days        = Column(Integer, nullable=False)
    evaluated_at        = Column(DateTime, nullable=False)
    actual_price        = Column(Float, nullable=False)
    predicted_direction = Column(String(10), nullable=False)
    actual_direction    = Column(String(10), nullable=False)
    direction_correct   = Column(Boolean, nullable=False)
    predicted_mid       = Column(Float, nullable=False)
    price_error_pct     = Column(Float, nullable=False)
    # Model that generated this prediction (populated for all new records)
    model_used          = Column(String(20), nullable=True)
    # What each blended model said on its own (NULL for single-model predictions)
    xgb_direction       = Column(String(10), nullable=True)
    lstm_direction      = Column(String(10), nullable=True)
    rf_direction        = Column(String(10), nullable=True)

    prediction = relationship("PredictionRecord", back_populates="accuracy_records")

    __table_args__ = (
        Index("ix_acc_ticker_horizon", "ticker", "horizon_days"),
    )


class TickerWeightsORM(Base):
    """Per-ticker learned signal weights, updated by the accuracy feedback loop."""
    __tablename__ = "ticker_weights"

    id           = Column(Integer, primary_key=True, autoincrement=True)
    ticker       = Column(String(20), unique=True, nullable=False, index=True)
    rsi          = Column(Float, nullable=False, default=1.0)
    macd         = Column(Float, nullable=False, default=1.5)
    trend        = Column(Float, nullable=False, default=2.0)
    volume       = Column(Float, nullable=False, default=0.8)
    bb           = Column(Float, nullable=False, default=1.0)
    stoch        = Column(Float, nullable=False, default=0.8)
    sentiment    = Column(Float, nullable=False, default=0.5)
    # Blend weights for ensemble predictor (XGBoost / LSTM / Random Forest)
    xgb_blend    = Column(Float, nullable=False, default=0.50)
    lstm_blend   = Column(Float, nullable=False, default=0.25)
    rf_blend     = Column(Float, nullable=False, default=0.25)
    update_count = Column(Integer, nullable=False, default=0)
    updated_at   = Column(DateTime, nullable=False, default=datetime.utcnow)


class SuggestionORM(Base):
    """One stock in one ranking run, later completed with what it earned."""
    __tablename__ = "suggestions"

    id                = Column(Integer, primary_key=True, autoincrement=True)
    generated_at      = Column(DateTime, nullable=False)
    bar_at            = Column(DateTime, nullable=False)     # price date the ranking used
    horizon_days      = Column(Integer, nullable=False)
    ticker            = Column(String(20), nullable=False)
    rank              = Column(Integer, nullable=False)      # 1 = best
    n_ranked          = Column(Integer, nullable=False)
    is_pick           = Column(Boolean, nullable=False)
    in_watchlist      = Column(Boolean, nullable=False)
    blocks            = Column(String(50), nullable=True)    # trade blocks it is in, comma-separated
    price             = Column(Float, nullable=False)
    typical_move      = Column(Float, nullable=True)         # one standard deviation, fraction
    momentum_6m       = Column(Float, nullable=True)
    earnings_surprise = Column(Float, nullable=True)         # percent
    earnings_in_days  = Column(Float, nullable=True)
    reasons           = Column(Text, nullable=True)          # JSON: what moved its rank up and down
    actual_return     = Column(Float, nullable=True)         # NULL until the horizon has passed
    average_return    = Column(Float, nullable=True)         # all ranked stocks, same period
    index_return      = Column(Float, nullable=True)         # S&P 500 index fund, same period

    __table_args__ = (
        Index("ix_suggestion_horizon_bar", "horizon_days", "bar_at"),
    )


class PaperHoldingORM(Base):
    """One ticker a strategy's paper portfolio switched to on a date."""
    __tablename__ = "paper_holdings"

    id        = Column(Integer, primary_key=True, autoincrement=True)
    strategy  = Column(String(20), nullable=False, index=True)
    formed_at = Column(DateTime, nullable=False)    # price date used; bought at the next open
    ticker    = Column(String(20), nullable=False)


class NewsCaseORM(Base):
    """One case of a news pattern seen after its rules were fixed, later completed with its result."""
    __tablename__ = "news_cases"

    id        = Column(Integer, primary_key=True, autoincrement=True)
    pattern   = Column(String(20), nullable=False)
    ticker    = Column(String(20), nullable=False)
    event_on  = Column(DateTime, nullable=False)
    days      = Column(Integer, nullable=False)       # holding period in days
    direction = Column(Integer, nullable=False)       # 1 = expected to rise, -1 = to fall
    detail    = Column(String(200), nullable=False)
    seen_at   = Column(DateTime, nullable=False)      # when the app first recorded it
    result    = Column(Float, nullable=True)          # NULL until the period has passed
    usual     = Column(Float, nullable=True)          # what was usual over the same period

    __table_args__ = (
        UniqueConstraint("pattern", "ticker", "event_on", "days", name="uq_news_case"),
    )


class AiBriefORM(Base):
    """The AI analyst's brief for one price date; a newer one for the same date replaces it."""
    __tablename__ = "ai_briefs"

    id           = Column(Integer, primary_key=True, autoincrement=True)
    bar_at       = Column(DateTime, nullable=False, unique=True)
    generated_at = Column(DateTime, nullable=False)
    model        = Column(String(100), nullable=False)
    inputs       = Column(String(64), nullable=False)      # changes when the picks or the news do
    body         = Column(Text, nullable=False)            # JSON of ai.brief.Brief


class SentimentSnapshotORM(Base):
    """Cached sentiment snapshot persisted after each analysis call."""
    __tablename__ = "sentiment_snapshots"

    id               = Column(Integer, primary_key=True, autoincrement=True)
    ticker           = Column(String(20), nullable=False, index=True)
    fetched_at       = Column(DateTime, nullable=False, index=True)
    window_hours     = Column(Integer, nullable=False, default=24)
    mention_count    = Column(Integer, nullable=False, default=0)
    sentiment_score  = Column(Float,   nullable=False, default=0.0)
    sentiment_velocity = Column(Float, nullable=False, default=0.0)
    bullish_ratio    = Column(Float,   nullable=False, default=0.5)
    engagement_score = Column(Float,   nullable=False, default=0.0)

    __table_args__ = (
        Index("ix_sentiment_ticker_fetched", "ticker", "fetched_at"),
    )
