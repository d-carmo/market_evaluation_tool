"""Ranked stock suggestions with their tested and live track record."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, Request, status
from sqlalchemy.orm import Session

from api.dependencies import get_config, get_db, verify_api_key
from api.limiter import limiter
from api.schemas import (
    BlockStockSchema, BlockTestSchema, HeadlineSchema, LiveRecordSchema, SuggestionSchema,
    SuggestionSetSchema, TrackRecordSchema, TradeBlockSchema,
)
from config import AppConfig
from prediction.ranking import BLOCKS, TRADING_COST, RankingModel
from sentiment.headlines import recent_headlines
from storage.repository import SuggestionRepository, block_weights
from suggestions import load_companies

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/suggestions", tags=["suggestions"])


@router.get("/", response_model=list[SuggestionSetSchema], dependencies=[Depends(verify_api_key)])
def get_suggestions(
    db: Session = Depends(get_db), config: AppConfig = Depends(get_config),
) -> list[SuggestionSetSchema]:
    """Latest ranking for every horizon; empty until the first update has run."""
    repo = SuggestionRepository(db)
    latest = {h: repo.latest(h) for h in config.horizons}
    news_until, news = recent_headlines(
        Path(config.news_db), {r.ticker for rows in latest.values() for r in rows})
    result = []
    for horizon, rows in latest.items():
        report = RankingModel(Path(config.model_dir), horizon).report()
        if not rows or report is None:
            continue
        before = repo.previous_ranks(horizon)
        then = before[1] if before else {}
        now = {r.ticker for r in rows if r.is_pick}
        result.append(SuggestionSetSchema(
            horizon_days=horizon, bar_at=rows[0].bar_at, generated_at=rows[0].generated_at,
            n_ranked=rows[0].n_ranked,
            tested=TrackRecordSchema(**asdict(report), verdict=report.verdict, cost=TRADING_COST),
            live=LiveRecordSchema(**repo.live_record(horizon)),
            news_until=news_until,
            compared_with=before and before[0],
            dropped=sorted(t for t, (_, pick) in then.items() if pick and t not in now),
            suggestions=[
                SuggestionSchema.model_validate(r).model_copy(
                    update={"headlines": [HeadlineSchema(**n) for n in news.get(r.ticker, [])],
                            "previous_rank": then.get(r.ticker, (None,))[0]})
                for r in rows
            ],
        ))
    return result


@router.get("/blocks", response_model=list[TradeBlockSchema], dependencies=[Depends(verify_api_key)])
def get_trade_blocks(
    db: Session = Depends(get_db), config: AppConfig = Depends(get_config),
) -> list[TradeBlockSchema]:
    """Every trade block with its expected outcome.

    Per period, the one with the largest lead over the index fund is recommended, unless none led after costs.
    """
    repo = SuggestionRepository(db)
    companies = load_companies()
    found = []
    for horizon in config.horizons:
        rows = repo.latest(horizon)
        for name, report in RankingModel(Path(config.model_dir), horizon).block_reports().items():
            stocks = [r for r in rows if name in (r.blocks or "").split(",")]
            if not any(r.typical_move for r in stocks):
                continue
            weights = block_weights(stocks)
            low, average, high = report.outlook(
                sum(w * r.typical_move for w, r in zip(weights, stocks) if r.typical_move))
            found.append(TradeBlockSchema(
                name=name, per_sector=BLOCKS[name].per_sector, horizon_days=horizon,
                bar_at=stocks[0].bar_at, generated_at=stocks[0].generated_at,
                sell_on=(stocks[0].bar_at + timedelta(days=horizon)).date(), recommended=False,
                outcome_low=low, outcome_average=average, outcome_high=high,
                tested=BlockTestSchema(**asdict(report), verdict=report.verdict, cost=TRADING_COST),
                live=LiveRecordSchema(**repo.live_blocks(horizon, name)),
                stocks=[BlockStockSchema(
                    ticker=r.ticker, rank=r.rank, price=r.price, weight=w,
                    typical_move=r.typical_move, momentum_6m=r.momentum_6m,
                    earnings_in_days=r.earnings_in_days, reasons=json.loads(r.reasons) if r.reasons else None,
                    **companies.get(r.ticker, {"name": r.ticker, "sector": "Unknown"}))
                    for w, r in zip(weights, stocks)],
            ))
    for horizon in config.horizons:
        ahead = [b for b in found if b.horizon_days == horizon and b.tested.verdict != "none"]
        if ahead:
            max(ahead, key=lambda b: (b.tested.verdict == "proven", b.tested.edge)).recommended = True
    return found


@router.post("/refresh", status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(verify_api_key)])
@limiter.limit("4/hour")
def refresh_suggestions(
    request: Request, background: BackgroundTasks, config: AppConfig = Depends(get_config),
) -> dict:
    """Start an update in the background; it takes a few minutes."""
    background.add_task(run_update, config)
    return {"status": "started"}


def run_update(config: AppConfig) -> None:
    """Update suggestions, strategies, news signals and the AI brief. Never raises."""
    from api.routes.brief import run_brief
    from news_signals import update_news_signals
    from storage.session import get_session
    from strategies import update_strategies
    from suggestions import update_suggestions
    db = next(get_session())
    try:
        logger.info("Suggestions: stored %d row(s)", update_suggestions(db, config))
    except Exception as exc:
        logger.error("Suggestions update failed: %s", exc)
        db.rollback()
    try:
        update_strategies(db, config)
        logger.info("Strategies updated")
    except Exception as exc:
        logger.error("Strategies update failed: %s", exc)
        db.rollback()
    try:
        update_news_signals(db, config)
        logger.info("News signals updated")
    except Exception as exc:
        logger.error("News signals update failed: %s", exc)
    finally:
        db.close()
    run_brief(config)
