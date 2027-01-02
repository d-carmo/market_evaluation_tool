"""Pydantic response/request schemas for the FastAPI service."""
from __future__ import annotations

import json
import re
from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, Field, field_validator

# Ticker symbols: 1–15 uppercase alphanumeric chars, hyphens, equals sign
_TICKER_RE = re.compile(r"^[A-Z0-9\-=]{1,15}$")


def _validate_ticker(v: str) -> str:
    v = v.strip().upper()
    if not _TICKER_RE.match(v):
        raise ValueError(
            f"Invalid ticker {v!r}. Must be 1–15 uppercase alphanumeric characters, hyphens, or '='."
        )
    return v


# ---------------------------------------------------------------------------
# Shared sub-models
# ---------------------------------------------------------------------------

class ForecastSchema(BaseModel):
    horizon_days: int
    low: float
    mid: float
    high: float
    direction: str
    confidence: float
    high_confidence: Optional[bool] = None
    chance_up: Optional[float] = None


class ScoreSchema(BaseModel):
    score: float
    action: str
    confidence: float
    signal_details: dict


class PredictionSchema(BaseModel):
    model: str
    current_price: float
    short_forecast: ForecastSchema
    long_forecast: ForecastSchema
    extended_forecast: Optional[ForecastSchema] = None


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

class AnalyzeRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=15)
    market_type: Optional[str] = None

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, v: str) -> str:
        return _validate_ticker(v)


class TickerReportSchema(BaseModel):
    ticker: str
    market_type: str
    generated_at: datetime
    score: ScoreSchema
    prediction: PredictionSchema
    prediction_id: Optional[int] = None

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# Chart data
# ---------------------------------------------------------------------------

class OHLCVPoint(BaseModel):
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    rsi_14: Optional[float] = None
    macd_hist: Optional[float] = None
    bb_upper: Optional[float] = None
    bb_lower: Optional[float] = None


class ChartDataSchema(BaseModel):
    ticker: str
    points: list[OHLCVPoint]


# ---------------------------------------------------------------------------
# Predictions (stored)
# ---------------------------------------------------------------------------

class StoredPredictionSchema(BaseModel):
    id: int
    ticker: str
    market_type: str
    generated_at: datetime
    model_used: str
    current_price: float
    short_horizon: int
    short_low: float
    short_mid: float
    short_high: float
    short_direction: str
    short_confidence: float
    long_horizon: int
    long_low: float
    long_mid: float
    long_high: float
    long_direction: str
    long_confidence: float
    extended_horizon: Optional[int] = None
    extended_low: Optional[float] = None
    extended_mid: Optional[float] = None
    extended_high: Optional[float] = None
    extended_direction: Optional[str] = None
    extended_confidence: Optional[float] = None
    short_chance_up: Optional[float] = None
    long_chance_up: Optional[float] = None
    extended_chance_up: Optional[float] = None
    composite_score: float
    action: str

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# Accuracy
# ---------------------------------------------------------------------------

class AccuracyRecordSchema(BaseModel):
    id: int
    prediction_id: int
    ticker: str
    horizon_days: int
    evaluated_at: datetime
    actual_price: float
    predicted_direction: str
    actual_direction: str
    direction_correct: bool
    predicted_mid: float
    price_error_pct: float
    model_used: Optional[str] = None
    xgb_direction: Optional[str] = None
    lstm_direction: Optional[str] = None
    rf_direction: Optional[str] = None

    model_config = {"from_attributes": True}


class AccuracySummarySchema(BaseModel):
    ticker: str
    horizon_days: int
    n_evaluated: int
    n_correct: Optional[int] = None
    direction_accuracy_pct: float
    always_up_accuracy_pct: Optional[float] = None   # baseline on the same outcomes
    mean_price_error_pct: float


class EvaluateResponse(BaseModel):
    evaluated: int
    records: list[AccuracyRecordSchema]


# ---------------------------------------------------------------------------
# ML
# ---------------------------------------------------------------------------

class RetrainResponse(BaseModel):
    ticker: str
    horizon: int
    success: bool
    message: str


class TrainAllResponse(BaseModel):
    results: list[RetrainResponse]


# ---------------------------------------------------------------------------
# Per-ticker learned weights
# ---------------------------------------------------------------------------

class TickerWeightsSchema(BaseModel):
    ticker: str
    rsi: float
    macd: float
    trend: float
    volume: float
    bb: float
    stoch: float
    xgb_blend: Optional[float] = None
    lstm_blend: Optional[float] = None
    rf_blend: Optional[float] = None
    update_count: int
    updated_at: datetime

    model_config = {"from_attributes": True}


class WeightsResetResponse(BaseModel):
    ticker: str
    reset: bool
    message: str


# ---------------------------------------------------------------------------
# Suggestions (returns are fractions per holding period)
# ---------------------------------------------------------------------------

class HeadlineSchema(BaseModel):
    published: str
    source: str
    headline: str
    url: str


class ReasonSchema(BaseModel):
    factor: str
    text: str
    share: float                        # part of all effects in the same direction


class ReasonsSchema(BaseModel):
    for_: list[ReasonSchema] = Field(default=[], alias="for")
    against: list[ReasonSchema] = []

    model_config = {"populate_by_name": True}


class SuggestionSchema(BaseModel):
    ticker: str
    rank: int
    is_pick: bool
    in_watchlist: bool
    price: float
    typical_move: Optional[float] = None
    momentum_6m: Optional[float] = None
    earnings_surprise: Optional[float] = None
    earnings_in_days: Optional[float] = None
    headlines: list[HeadlineSchema] = []
    reasons: Optional[ReasonsSchema] = None     # why the model ranks it here
    previous_rank: Optional[int] = None         # None if it was not listed before

    @field_validator("reasons", mode="before")
    @classmethod
    def _parse_reasons(cls, value):
        return json.loads(value) if isinstance(value, str) else value

    model_config = {"from_attributes": True}


class TrackRecordSchema(BaseModel):
    test_from: str
    n_dates: int
    n_stocks: int
    picks_return: float
    index_return: float                 # S&P 500 index fund, same days
    edge: float                         # lead over the index fund
    edge_low: float
    edge_high: float
    fair_edge: float                    # lead over equally volatile stocks
    fair_low: float
    fair_high: float
    picks_up: float
    average_up: float
    bad_period: float
    years_ahead: int
    years: int
    verdict: str
    cost: float


class LiveRecordSchema(BaseModel):
    n: int
    picks_return: Optional[float] = None
    index_return: Optional[float] = None
    picks_up: Optional[float] = None


class SuggestionSetSchema(BaseModel):
    horizon_days: int
    bar_at: datetime
    generated_at: datetime
    n_ranked: int
    tested: TrackRecordSchema
    live: LiveRecordSchema
    compared_with: Optional[datetime] = None    # price date of the ranking before this one
    dropped: list[str] = []                     # picks then, but not now
    news_until: Optional[date] = None   # newest collected headline
    suggestions: list[SuggestionSchema]


class BlockStockSchema(BaseModel):
    ticker: str
    name: str
    sector: str
    rank: int
    price: float
    weight: float                          # share of the money, less for stocks that move more
    typical_move: Optional[float] = None
    momentum_6m: Optional[float] = None
    earnings_in_days: Optional[float] = None
    reasons: Optional[ReasonsSchema] = None


class BlockTestSchema(TrackRecordSchema):
    chance_profit: float
    chance_profit_index: float
    chance_beat: float


class TradeBlockSchema(BaseModel):
    """Stocks to buy together. Outcomes are after costs, returns as fractions."""

    name: str
    per_sector: Optional[int] = None    # most stocks from one sector
    horizon_days: int
    bar_at: datetime                    # buy at the next market open
    generated_at: datetime
    sell_on: date                       # or the next trading day
    recommended: bool
    outcome_low: float                  # 1 in 10 did worse
    outcome_average: float
    outcome_high: float                 # 1 in 10 did better
    tested: BlockTestSchema
    live: LiveRecordSchema
    stocks: list[BlockStockSchema]


# ---------------------------------------------------------------------------
# Strategies (returns are fractions; leads are [mean, low, high] per year)
# ---------------------------------------------------------------------------

class StrategyResultSchema(BaseModel):
    since: date
    months: int
    growth: float                      # per year
    worst_drop: float
    worst_year: Optional[float] = None
    months_up: float
    years_ahead: int                   # full years ahead of the index
    years: int
    lead_index: list[float]
    lead_average: Optional[list[float]] = None


class StrategySchema(BaseModel):
    name: str
    recent: StrategyResultSchema       # the same months for every strategy
    longest: StrategyResultSchema


class FundSchema(StrategyResultSchema):
    ticker: str
    strategy: str


class ValuationTestSchema(StrategyResultSchema):
    valuation: str


class LightStateSchema(BaseModel):
    light: str
    share: float
    next_month: float
    chance_up: float
    bad_month: float
    block_weeks: int
    block_lead: Optional[float] = None
    block_range: Optional[list[float]] = None


class LightSchema(BaseModel):
    now: str
    since: date                        # last day with another colour
    index_vs_average: float
    vix: float
    tested_from: date
    states: list[LightStateSchema]


class CompanySchema(BaseModel):
    ticker: str
    name: str
    sector: str
    in_watchlist: bool
    in_index: bool
    price: float
    valuation: str
    price_vs_peers: Optional[float] = None
    price_vs_history: Optional[float] = None
    pe: Optional[float] = None
    pe_sector: Optional[float] = None
    quality_rank: Optional[float] = None
    momentum_rank: Optional[float] = None
    momentum: Optional[float] = None
    above_trend: Optional[bool] = None


class CryptoStrategySchema(BaseModel):
    name: str
    recent: StrategyResultSchema


class CryptoStateSchema(BaseModel):
    above: bool                        # Bitcoin above its 200-day average
    share: float
    typical_month: float
    chance_up: float
    bad_month: float


class CryptoStageSchema(BaseModel):
    halving: int
    next_180_days: float


class CryptoShareSchema(BaseModel):
    strategy: str
    share: float
    growth: float
    worst_drop: float
    worst_year: Optional[float] = None


class RangeSchema(BaseModel):
    days: int
    low: float       # 4 in 5 moves end between low and high
    high: float


class CoinSchema(BaseModel):
    ticker: str
    price: float
    month: Optional[float] = None
    year: Optional[float] = None
    vs_average: Optional[float] = None
    from_peak: float
    worst_drop: float
    moves_with_bitcoin: Optional[float] = None
    ranges: Optional[list[RangeSchema]] = None


class CryptoReportSchema(BaseModel):
    strategies: list[CryptoStrategySchema]
    above_average: bool
    bitcoin_vs_average: float
    bitcoin_from_peak: float
    shock_on: Optional[date] = None    # a recent Bitcoin crash day
    days_since_halving: int
    same_stage: list[CryptoStageSchema]
    states: list[CryptoStateSchema]
    shares: list[CryptoShareSchema]
    coins: list[CoinSchema]
    holdings: dict[str, list[str]]


class ShortlistSchema(BaseModel):
    tickers: list[str]
    tested: StrategyResultSchema


class OddsSchema(BaseModel):
    n: int
    gain: float                        # share of periods with a gain, after costs
    beat: float                        # share of periods ahead of the index fund
    same: float                        # share equal to it, because the option held the fund
    beat_low: float
    beat_high: float
    average: float
    lead: float                        # average, minus the index fund's
    lead_low: float                    # lower end of the lead's 95% range
    bad: float                         # worst 1 in 20


class OptionOddsSchema(BaseModel):
    days: int
    name: str
    years: int                         # length of `recent`: crypto changes faster than stocks
    in_cash: bool                      # its rule says to stay out today
    proven: bool                       # its lead over the index fund is beyond luck
    recent: OddsSchema                 # last `years` years
    longest: OddsSchema                # since 2017; crypto: last five years


class StrategyReportSchema(BaseModel):
    generated_at: datetime
    bar_at: date
    strategies: list[StrategySchema]
    funds: list[FundSchema]
    monthly: dict[str, list[str | float | None]]
    light: LightSchema
    valuation_test: list[ValuationTestSchema]
    companies: list[CompanySchema]
    holdings: dict[str, list[str]]
    shortlists: dict[str, ShortlistSchema] = {}
    odds: list[OptionOddsSchema] = []
    crypto: Optional[CryptoReportSchema] = None
    paper: dict[str, str | list[str | float | None] | None]


# ── News & events ─────────────────────────────────────────────────────────────

class PatternRecordSchema(BaseModel):
    pattern: str
    days: int                          # 0 = until the next Fed meeting
    n: int
    lead: Optional[float] = None       # against usual, in the expected direction
    low: Optional[float] = None        # 95% range; None with cases in fewer than 5 months
    high: Optional[float] = None
    right: Optional[float] = None      # share that went the expected way
    result: Optional[float] = None     # what the price did, on average


class NewsLinkSchema(BaseModel):
    headline: str
    url: str


class CompanySignalSchema(BaseModel):
    ticker: str
    name: str
    in_watchlist: bool
    event_on: date
    direction: int
    move: float
    size: float                        # in usual daily moves
    headlines: int
    since_open: Optional[float] = None
    watch_until: date
    links: list[NewsLinkSchema]


class LaunchSchema(BaseModel):
    date: date
    name: str
    ticker: str


class RiseTalkSchema(BaseModel):
    since: date
    meeting: date


class RateOutlookSchema(BaseModel):
    meeting: date
    days_left: int
    call: str                          # cut, hold or rise
    rate: float
    bills: float
    n: int
    right: float
    hold_share: float
    call_n: int
    call_right: Optional[float] = None


class CalendarEntrySchema(BaseModel):
    date: date
    kind: str
    name: Optional[str] = None


class DaySizeSchema(BaseModel):
    n: int
    ratio: float                       # 1.2 = moves are 20% bigger than on other days


class NewsCaseSchema(BaseModel):
    pattern: str
    ticker: str
    event_on: datetime
    days: int
    direction: int
    detail: str
    seen_at: datetime
    result: Optional[float] = None
    usual: Optional[float] = None


class NewsReportSchema(BaseModel):
    generated_at: datetime
    bar_at: date
    news_until: Optional[date] = None
    years: int
    live_from: date
    records: list[PatternRecordSchema]
    companies: list[CompanySignalSchema]
    launches: list[LaunchSchema]
    rise_talk_open: Optional[RiseTalkSchema] = None
    talk: Optional[float] = None       # rate-cut (+) against rate-rise (-) headlines, -1 to 1
    outlook: Optional[RateOutlookSchema] = None
    calendar: list[CalendarEntrySchema]
    day_sizes: dict[str, dict[str, DaySizeSchema]]
    live: list[NewsCaseSchema]


class BriefIdeaSchema(BaseModel):
    ticker: str
    name: str
    chance_beat_index: int             # the AI's own estimate, percent
    why: str
    risk: str
    would_change: str
    price: Optional[float] = None
    rank: Optional[int] = None
    typical_move: Optional[float] = None


class BriefHorizonSchema(BaseModel):
    days: int
    better_odds: str                   # index or ideas
    chance_index_up: int
    summary: str
    index_gained: Optional[float] = None   # tested, past five years
    picks_beat: Optional[float] = None
    picks_proven: bool
    ideas: list[BriefIdeaSchema]


class BriefConnectionSchema(BaseModel):
    finding: str
    evidence: str
    strength: str


class BriefWatchSchema(BaseModel):
    date: str
    what: str


class BriefSchema(BaseModel):
    bar_at: datetime
    generated_at: datetime
    model: str
    headline: str
    summary: str
    horizons: list[BriefHorizonSchema]
    connections: list[BriefConnectionSchema]
    crypto: str
    watch: list[BriefWatchSchema]


class BriefLiveSchema(BaseModel):
    days: int
    n: int
    briefs: int
    average: float
    index_average: float
    said: float
    happened: float


class PracticeScoreSchema(BaseModel):
    days: int
    windows: int
    gain: float
    index_gain: float
    beat: float
    ranking_beat: float
    average: float
    index_average: float
    ranking_average: float
    followed_average: float
    lead: float
    lead_low: float
    lead_high: float
    over_ranking: float
    over_ranking_low: float
    over_ranking_high: float
    said: float
    happened: float
    error: float
    error_flat: float
    index_error: float
    index_error_flat: float
    proven: bool


class LessonSchema(BaseModel):
    lesson: str
    support: str


class LessonsPeriodSchema(BaseModel):
    days: int
    lead_with: float
    lead_without: float


class LessonsEffectSchema(BaseModel):
    windows: int
    periods: list[LessonsPeriodSchema]
    used: bool                         # whether the live brief gets the lessons


class PracticeSchema(BaseModel):
    model: str
    windows: int
    first: date
    last: date
    lessons: list[LessonSchema]
    lessons_effect: Optional[LessonsEffectSchema] = None
    scores: list[PracticeScoreSchema]


class BriefReportSchema(BaseModel):
    enabled: bool
    writing: bool
    error: Optional[str] = None
    brief: Optional[BriefSchema] = None
    live: list[BriefLiveSchema]
    practice: Optional[PracticeSchema] = None
