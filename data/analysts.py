"""Analyst profit forecasts and rating changes from Yahoo Finance, kept for later testing.

Yahoo shows forecasts only as they are now and as they were 7, 30, 60 and 90 days ago, so a
longer history exists only if it is saved as time passes. Rating and price-target changes
carry their own dates and go back years.

Nothing here feeds a model yet. `python -m data.analysts` saves today's figures by hand.
"""
from __future__ import annotations

import logging
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

_RATINGS_EVERY_DAYS = 7
_PAST = {"current": 0, "7daysAgo": 7, "30daysAgo": 30, "60daysAgo": 60, "90daysAgo": 90}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS estimates (
    ticker TEXT NOT NULL,
    period_end TEXT NOT NULL,       -- end of the quarter or year being forecast
    span TEXT NOT NULL,             -- 'q' or 'y'
    as_of TEXT NOT NULL,            -- day the forecast was valid
    eps REAL NOT NULL,              -- average forecast of profit per share
    eps_low REAL, eps_high REAL, analysts INTEGER, revenue REAL,
    raised_30d INTEGER, lowered_30d INTEGER,
    seen INTEGER NOT NULL,          -- 1 saved on that day, 0 reported later by Yahoo
    PRIMARY KEY (ticker, period_end, span, as_of));
CREATE TABLE IF NOT EXISTS ratings (
    ticker TEXT NOT NULL, at TEXT NOT NULL, firm TEXT NOT NULL,
    grade TEXT, previous_grade TEXT, action TEXT, target REAL, previous_target REAL,
    first_seen TEXT NOT NULL,       -- day it was saved here
    PRIMARY KEY (ticker, at, firm));
"""


def save_analysts(tickers: list[str], path: Path, max_workers: int = 4) -> dict[str, int]:
    """Save today's forecasts, and new rating changes about weekly. Returns rows added."""
    today = datetime.now(timezone.utc).date()
    with sqlite3.connect(path) as db:
        db.executescript(_SCHEMA)
        done = {t for t, in db.execute(
            "SELECT DISTINCT ticker FROM estimates WHERE as_of = ? AND seen = 1", (today.isoformat(),))}
        since = (today - timedelta(days=_RATINGS_EVERY_DAYS)).isoformat()
        rated = {t for t, in db.execute(
            "SELECT ticker FROM ratings GROUP BY ticker HAVING MAX(first_seen) > ?", (since,))}
        before = _counts(db)
        wanted = [t for t in tickers if t not in done]
        failed = 0
        with ThreadPoolExecutor(max_workers) as pool:
            for estimates, ratings in pool.map(lambda t: _fetch(t, today, t not in rated), wanted):
                failed += not estimates
                # A forecast seen on its day is never replaced by Yahoo's later account of it
                db.executemany(f"INSERT OR IGNORE INTO estimates VALUES ({','.join('?' * 12)})", estimates)
                db.executemany(f"INSERT OR IGNORE INTO ratings VALUES ({','.join('?' * 9)})", ratings)
                db.commit()
        if failed:
            logger.warning("Analysts: no forecasts for %d of %d tickers", failed, len(wanted))
        return {name: n - before[name] for name, n in _counts(db).items()}


def _counts(db: sqlite3.Connection) -> dict[str, int]:
    return {t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("estimates", "ratings")}


def _fetch(ticker: str, today: date, with_ratings: bool) -> tuple[list[tuple], list[tuple]]:
    source = yf.Ticker(ticker)
    estimates, ratings = [], []
    try:
        source.eps_trend                 # loads the raw data, which alone has the period ends
        estimates = parse_estimates(ticker, source._analysis._earnings_trend or [], today)
    except Exception as exc:
        logger.debug("Forecasts of %s unavailable: %s", ticker, exc)
    if with_ratings:
        try:
            ratings = parse_ratings(ticker, source.upgrades_downgrades, today)
        except Exception as exc:
            logger.debug("Ratings of %s unavailable: %s", ticker, exc)
    return estimates, ratings


def parse_estimates(ticker: str, trend: list[dict], today: date) -> list[tuple]:
    """Rows for the current forecast and Yahoo's earlier ones, for each quarter and year."""
    def number(item: dict, *keys: str):
        for key in keys:
            item = item.get(key) or {}
        return item.get("raw")

    rows = []
    for item in trend:
        if not item.get("endDate") or item.get("period") not in ("0q", "+1q", "0y", "+1y"):
            continue
        for name, days in _PAST.items():
            eps = number(item, "epsTrend", name)
            if eps is None:
                continue
            now = days == 0
            extra = [number(item, *keys) if now else None for keys in (
                ("earningsEstimate", "low"), ("earningsEstimate", "high"),
                ("earningsEstimate", "numberOfAnalysts"), ("revenueEstimate", "avg"),
                ("epsRevisions", "upLast30days"), ("epsRevisions", "downLast30days"))]
            rows.append((ticker, item["endDate"], item["period"][-1],
                         (today - timedelta(days=days)).isoformat(), eps, *extra, int(now)))
    return rows


def parse_ratings(ticker: str, raw: pd.DataFrame | None, today: date) -> list[tuple]:
    """One row per rating or price-target change. Yahoo writes a missing target as 0."""
    if raw is None or raw.empty:
        return []
    def text(value) -> str | None:
        return value if isinstance(value, str) and value else None
    def price(value) -> float | None:
        return float(value) if pd.notna(value) and value > 0 else None
    return [(ticker, at.isoformat(), r["Firm"], text(r["ToGrade"]), text(r["FromGrade"]), text(r["Action"]),
             price(r.get("currentPriceTarget")), price(r.get("priorPriceTarget")), today.isoformat())
            for at, r in raw.iterrows() if text(r["Firm"])]


def main() -> None:
    from config import load_config
    from suggestions import load_universe
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    added = save_analysts(sorted(load_universe()), Path(load_config().analysts_db))
    print(f"Added {added['estimates']} forecasts and {added['ratings']} rating changes")


if __name__ == "__main__":
    main()
