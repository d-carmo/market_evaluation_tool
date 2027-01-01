"""Recent headlines per company from the news database, shown as context only.

News did not improve the stock ranking in testing (see ACCURACY_PLAN.md), so nothing
here feeds a model.
"""
from __future__ import annotations

import logging
import sqlite3
from datetime import timedelta, date
from pathlib import Path

from sentiment.companies import CompanyMatcher

logger = logging.getLogger(__name__)


def recent_headlines(
    db_path: Path, tickers: set[str], days: int = 7, per_ticker: int = 3
) -> tuple[date | None, dict[str, list[dict]]]:
    """(newest headline date, {ticker: newest headlines first}) for the last `days` days.

    Empty when the database is missing or cannot be read.
    """
    path = Path(db_path).resolve()
    if not path.exists():
        return None, {}
    try:
        with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=5) as db:
            newest = db.execute("SELECT max(published) FROM headlines").fetchone()[0]
            since = (date.today() - timedelta(days=days)).isoformat()
            rows = db.execute(
                "SELECT published, source, headline, url FROM headlines "
                "WHERE published >= ? ORDER BY published DESC", (since,)).fetchall()
    except sqlite3.Error as exc:
        logger.warning("Cannot read headlines: %s", exc)
        return None, {}

    matcher = CompanyMatcher.from_file()
    found: dict[str, list[dict]] = {}
    seen: set[tuple[str, str]] = set()
    for published, source, headline, url in rows:
        if not url.startswith("https://"):
            continue
        for ticker in matcher.match(headline) & tickers:
            items = found.setdefault(ticker, [])
            if len(items) < per_ticker and (ticker, headline) not in seen:
                seen.add((ticker, headline))
                items.append({"published": published, "source": source,
                              "headline": headline, "url": url})
    return (date.fromisoformat(newest) if newest else None), found
