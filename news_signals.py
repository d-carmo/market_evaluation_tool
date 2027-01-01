#!/usr/bin/env python3
"""Update the News & events tab: open signals, their five-year record, the calendar.

Runs daily after `strategies.py`. By hand:  python news_signals.py
Headlines come from `news.db`, which only `scripts/collect_news.py` fills.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from config import AppConfig, load_config
from data import fetch_all
from data.cache import DataCache
from data.events import fill_decisions, load_events, rate_level
from data.exceptions import MLError
from prediction import news_patterns as patterns
from sentiment.companies import CompanyMatcher
from storage.repository import NewsCaseRepository, TickerRepository
from strategies import BILL_RATE, _index_prices, _wide
from suggestions import load_companies, load_universe

logger = logging.getLogger(__name__)

REPORT_FILE = "news_signals.json"
YEARS = 5
LIVE_FROM = pd.Timestamp("2026-12-31")     # the rules were fixed on data up to the day before
INDEX, TECH, BANKS, BITCOIN = "SPY", "QQQ", "XLF", "BTC-USD"
PATTERNS = ("company", "company_moderate", "launch", "banks_after_rise", "rise_talk")
_CALENDAR_DAYS = 45
_MAX_COMPANIES = 4                          # a headline naming more is a list, not news about one


def update_news_signals(db: Session, config: AppConfig) -> dict:
    """Recompute everything the tab shows, log new cases and save the report."""
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    since = today - pd.DateOffset(years=YEARS)
    events = fill_decisions(load_events(), today)
    headlines = read_headlines(Path(config.news_db), since - pd.Timedelta(days=100))
    stocks, coins = _prices(db, config, events, today)
    members, companies = load_universe(), load_companies()
    opens, closes = (frame.drop(columns=[INDEX, TECH, BANKS]) for frame in stocks)
    news_until = headlines["day"].max() if len(headlines) else None

    cases, moves, talk = [], pd.DataFrame(), None
    if len(headlines):
        mentions = company_mentions(headlines)
        days = pd.date_range(headlines["day"].min(), max(today, news_until))
        counts = mentions.groupby(["day", "ticker"]).size().unstack(fill_value=0).reindex(days, fill_value=0)
        moves = patterns.company_moves(closes, counts, members, since)
        cases.append(patterns.company_cases(moves, opens, closes, members))
        talk = patterns.fed_talk(headlines, news_until)
        cases.append(patterns.rise_talk_cases(events[events["date"] >= since], talk,
                                         stocks[0][TECH], stocks[1][TECH], TECH))
    cases.append(patterns.bank_cases(events[events["date"] >= since], stocks[1][BANKS], BANKS))
    cases.append(patterns.launch_cases(events, coins, today - pd.Timedelta(days=1)))
    cases = pd.concat([c for c in cases if len(c)], ignore_index=True)

    repo = NewsCaseRepository(db)
    repo.sync(cases[cases["event_on"] >= LIVE_FROM])
    funds = _index_prices(Path(".cache"))
    outlook = patterns.rate_outlook(events, funds[f"{BILL_RATE} close"].dropna(), rate_level(events), today, since)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "bar_at": str(closes.index[-1].date()),
        "news_until": None if news_until is None else str(news_until.date()),
        "years": YEARS,
        "live_from": str(LIVE_FROM.date()),
        "records": [{"pattern": p, "days": int(d), **patterns.record(g)}
                    for p in PATTERNS for d, g in _by_period(cases[cases["pattern"] == p])],
        "companies": _open_companies(moves, opens, closes, today, companies, db,
                                     mentions if len(headlines) else None),
        "launches": _launches(events, today),
        "rise_talk_open": _open_rise_talk(cases, events, today),
        "talk": None if talk is None or pd.isna(talk.iloc[-1]) else float(talk.iloc[-1]),
        "outlook": outlook,
        "calendar": _calendar(events, today),
        "day_sizes": patterns.day_sizes(events, {"stocks": stocks[1][INDEX].dropna().pct_change(),
                                            "bitcoin": coins[BITCOIN].dropna().pct_change()}, since),
    }
    path = Path(config.model_dir) / REPORT_FILE
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, allow_nan=False))
    os.replace(temp, path)
    return report


def load_report(db: Session, config: AppConfig) -> dict | None:
    """The saved report with the live log added; None until the first update."""
    path = Path(config.model_dir) / REPORT_FILE
    if not path.exists():
        return None
    return {**json.loads(path.read_text()), "live": NewsCaseRepository(db).all()}


# ── Inputs ────────────────────────────────────────────────────────────────────

def read_headlines(path: Path, since: pd.Timestamp) -> pd.DataFrame:
    """Headlines since a day, each once per day: day, headline, url. Empty without a database."""
    empty = pd.DataFrame({"day": pd.Series(dtype="datetime64[ns]"), "headline": [], "url": []})
    path = path.resolve()
    if not path.exists():
        return empty
    try:
        with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=5) as db:
            rows = pd.read_sql("SELECT published AS day, headline, url FROM headlines WHERE published >= ?",
                               db, params=(str(since.date()),))
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        logger.warning("Cannot read headlines: %s", exc)
        return empty
    rows["day"] = pd.to_datetime(rows["day"])
    return rows.drop_duplicates(["day", "headline"], ignore_index=True)


def company_mentions(headlines: pd.DataFrame) -> pd.DataFrame:
    """One row per headline and company it names."""
    matcher = CompanyMatcher.from_file()
    found = [sorted(matcher.match(h)) for h in headlines["headline"]]
    rows = headlines.assign(ticker=found)
    return rows[[0 < len(f) <= _MAX_COMPANIES for f in found]].explode("ticker", ignore_index=True)


def _prices(db: Session, config: AppConfig, events: pd.DataFrame,
            today: pd.Timestamp) -> tuple[tuple[pd.DataFrame, pd.DataFrame], pd.DataFrame]:
    """(stock and fund opens, closes) and coin closes, finished days only."""
    cache = DataCache(Path(".cache"), config.cache_ttl_hours)
    watchlist = {t for t, m in TickerRepository(db).get_all_active().items() if m == "stock"}
    symbols = sorted(watchlist | set(load_universe()) | {INDEX, TECH, BANKS})
    data = fetch_all(dict.fromkeys(symbols, "stock"), config.suggestion_history_days, cache,
                     config.max_fetch_workers)
    if not {INDEX, TECH, BANKS} <= set(data) or len(data) < 60:
        raise MLError(f"news signals need the index funds and more stocks, got {len(data)}")
    opens, closes = _wide(data, "open"), _wide(data, "close")
    closes = closes[(closes.notna().sum(axis=1) >= len(data) / 5) & (closes.index < today)]
    launched = set(events.loc[events["kind"] == "launch", "ticker"])
    coins = fetch_all(dict.fromkeys(sorted(launched | {BITCOIN}), "crypto"), config.historical_days_crypto,
                      cache, config.max_fetch_workers)
    if BITCOIN not in coins:
        raise MLError("news signals need Bitcoin prices")
    coin_closes = _wide(coins, "close")
    return (opens.reindex(closes.index), closes), coin_closes[coin_closes.index < today]


# ── What is open now ──────────────────────────────────────────────────────────

def _by_period(cases: pd.DataFrame):
    """Cases by holding period; rate-rise talk lasts until a meeting, so it is one group."""
    if len(cases) and cases["pattern"].iloc[0] == "rise_talk":
        return [(0, cases)]
    return cases.groupby("days")


def _open_companies(moves: pd.DataFrame, opens: pd.DataFrame, closes: pd.DataFrame, today: pd.Timestamp,
                    companies: dict, db: Session, mentions: pd.DataFrame | None) -> list[dict]:
    """Companies that made a strong move less than a week ago, biggest first."""
    if moves.empty:
        return []
    watchlist = set(TickerRepository(db).get_all_active())
    out = []
    recent = moves[(moves["event_on"] > today - pd.Timedelta(days=7))
                   & (moves["size"].abs() > patterns.STRONG_MOVE)]
    for m in recent.itertuples():
        about = mentions[(mentions["ticker"] == m.ticker) & (mentions["day"] == m.event_on)]
        links = [{"headline": r.headline, "url": r.url} for r in about.itertuples()
                 if r.url.startswith("https://")][:3]
        after = opens.loc[opens.index > m.event_on, m.ticker]
        last = closes[m.ticker].iloc[-1]
        out.append({
            "ticker": m.ticker, "name": companies.get(m.ticker, {}).get("name", m.ticker),
            "in_watchlist": m.ticker in watchlist, "event_on": str(m.event_on.date()),
            "direction": int(np.sign(m.size)),
            "move": float(m.move), "size": float(abs(m.size)), "headlines": m.headlines,
            "since_open": float(last / after.iloc[0] - 1) if len(after) and after.iloc[0] > 0
            and np.isfinite(last) else None,
            "watch_until": str((m.event_on + pd.Timedelta(days=7)).date()), "links": links})
    return sorted(out, key=lambda r: -r["size"])


def _launches(events: pd.DataFrame, today: pd.Timestamp) -> list[dict]:
    """Launches of the last 30 days and all that are planned."""
    near = events[events["kind"].eq("launch") & (events["date"] >= today - pd.Timedelta(days=30))]
    return [{"date": str(e.date.date()), "name": e.name, "ticker": e.ticker}
            for e in near.itertuples(index=False)]


def _open_rise_talk(cases: pd.DataFrame, events: pd.DataFrame, today: pd.Timestamp) -> dict | None:
    """The signal in force until the next meeting, if there is one."""
    talk = cases[(cases["pattern"] == "rise_talk") & cases["result"].isna()]
    ahead = events.loc[events["kind"].eq("fed") & (events["date"] > today), "date"]
    if talk.empty or ahead.empty:
        return None
    start = talk["event_on"].iloc[-1]
    return {"since": str(start.date()), "meeting": str(ahead.iloc[0].date())}


def _calendar(events: pd.DataFrame, today: pd.Timestamp) -> list[dict]:
    ahead = events[(events["date"] >= today) & (events["date"] <= today + pd.Timedelta(days=_CALENDAR_DAYS))]
    return [{"date": str(e.date.date()), "kind": e.kind,
             "name": e.name if isinstance(e.name, str) else None} for e in ahead.itertuples(index=False)]


def main() -> None:
    from storage.session import get_session, init_db
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    config = load_config()
    init_db(config.db_url)
    db = next(get_session())
    try:
        report = update_news_signals(db, config)
        print(f"{len(report['companies'])} open company signals; headlines up to {report['news_until']}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
