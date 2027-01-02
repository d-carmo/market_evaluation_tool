"""The AI analyst's brief with its live and practice record."""
from __future__ import annotations

import logging

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from ai.brief import load_brief, update_brief
from api.dependencies import get_config, get_db, verify_api_key
from api.limiter import limiter
from api.schemas import BriefReportSchema
from config import AppConfig

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/brief", tags=["brief"])


@router.get("/", response_model=BriefReportSchema, dependencies=[Depends(verify_api_key)])
def get_brief(db: Session = Depends(get_db), config: AppConfig = Depends(get_config)) -> dict:
    """The newest brief; `brief` is null until one has been written."""
    return load_brief(db, config)


@router.post("/refresh", status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(verify_api_key)])
@limiter.limit("6/hour")
def refresh_brief(
    request: Request, background: BackgroundTasks, config: AppConfig = Depends(get_config),
) -> dict:
    """Write a new brief in the background; it takes a minute or two."""
    if not config.ai_enabled:
        raise HTTPException(status.HTTP_409_CONFLICT, "The AI analyst is turned off (AI_ENABLED)")
    background.add_task(run_brief, config, True)
    return {"status": "started"}


def run_brief(config: AppConfig, force: bool = False) -> None:
    """Update the brief in a session of its own. Never raises."""
    from storage.session import get_session
    db = next(get_session())
    try:
        if update_brief(db, config, force):
            logger.info("AI brief written")
    except Exception as exc:
        logger.error("AI brief failed: %s", exc)
        db.rollback()
    finally:
        db.close()
