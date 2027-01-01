"""Strategy comparison, market light, company valuations and paper portfolios."""
from __future__ import annotations

from fastapi import APIRouter, Depends

from api.dependencies import get_config, verify_api_key
from api.schemas import StrategyReportSchema
from config import AppConfig
from strategies import load_report

router = APIRouter(prefix="/strategies", tags=["strategies"])


@router.get("/", response_model=StrategyReportSchema | None, dependencies=[Depends(verify_api_key)])
def get_strategies(config: AppConfig = Depends(get_config)) -> dict | None:
    """The latest report; null until the first update has run."""
    return load_report(config)
