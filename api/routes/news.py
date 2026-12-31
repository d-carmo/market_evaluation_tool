"""News and event signals with their record and live log."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from api.dependencies import get_config, get_db, verify_api_key
from api.schemas import NewsReportSchema
from config import AppConfig
from news_signals import load_report

router = APIRouter(prefix="/news", tags=["news"])


@router.get("/", response_model=NewsReportSchema | None, dependencies=[Depends(verify_api_key)])
def get_news(db: Session = Depends(get_db), config: AppConfig = Depends(get_config)) -> dict | None:
    """The latest report; null until the first update has run."""
    return load_report(db, config)
