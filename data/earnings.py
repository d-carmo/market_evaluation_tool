"""Earnings dates and EPS surprises from Yahoo Finance, cached on disk."""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

_COLUMNS = ["ticker", "day", "available", "surprise", "fetched_at"]
_MARKET_OPEN = 9.5   # New York time, in hours


def load_earnings(tickers: list[str], cache_dir: Path, max_age_days: float = 3,
                  max_workers: int = 4) -> pd.DataFrame:
    """Earnings history and upcoming dates; stale or missing tickers are refetched.

    A ticker that cannot be fetched keeps its cached rows, if any.
    """
    path = Path(cache_dir) / "earnings.parquet"
    cached = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=_COLUMNS)
    age = time.time() - cached.groupby("ticker")["fetched_at"].max()
    fresh = set(age[age < max_age_days * 86400].index)
    wanted = [t for t in tickers if t not in fresh]
    if wanted:
        with ThreadPoolExecutor(max_workers) as pool:
            fetched = [f for f in pool.map(_fetch, wanted) if f is not None]
        if fetched:
            new = pd.concat(fetched, ignore_index=True)
            kept = cached[~cached["ticker"].isin(new["ticker"])]
            cached = pd.concat([kept, new], ignore_index=True) if len(kept) else new
            path.parent.mkdir(parents=True, exist_ok=True)
            cached.to_parquet(path)
        if len(fetched) < len(wanted):
            logger.warning("Earnings: %d of %d tickers unavailable",
                           len(wanted) - len(fetched), len(wanted))
    return cached[cached["ticker"].isin(tickers)].reset_index(drop=True)


def _fetch(ticker: str) -> pd.DataFrame | None:
    try:
        raw = yf.Ticker(ticker).get_earnings_dates(limit=70)
    except Exception as exc:
        logger.debug("Earnings fetch failed for %s: %s", ticker, exc)
        return None
    return None if raw is None or raw.empty else parse_earnings(ticker, raw)


def parse_earnings(ticker: str, raw: pd.DataFrame) -> pd.DataFrame:
    """One row per report: its day, the first day it can be acted on, and the surprise."""
    times = pd.DatetimeIndex(raw.index).tz_convert("America/New_York")
    day = times.tz_localize(None).normalize()
    after_open = (times.hour + times.minute / 60) >= _MARKET_OPEN
    out = pd.DataFrame({
        "ticker": ticker,
        "day": day,
        "available": day + pd.to_timedelta(after_open.astype(int), unit="D"),
        "surprise": raw["Surprise(%)"].astype(float).clip(-50, 50).to_numpy(),
        "fetched_at": time.time(),
    })
    out = out.dropna(subset=["day"])
    return out.drop_duplicates("day").sort_values("day", ignore_index=True)
