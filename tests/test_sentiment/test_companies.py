"""Matching headlines to companies, and reading them for the Top picks tab."""
from __future__ import annotations

import sqlite3
from datetime import date, timedelta

import pytest

from sentiment.companies import CompanyMatcher
from sentiment.headlines import recent_headlines


@pytest.fixture(scope="module")
def matcher():
    return CompanyMatcher.from_file()


@pytest.mark.parametrize("headline, tickers", [
    ("micron gives bullish revenue earnings forecasts", {"MU"}),
    ("google and facebook face new rules", {"GOOGL", "META"}),
    ("jpmorgan cuts tesla target", {"JPM", "TSLA"}),
    ("fed hits inflation target as visa backlog grows", set()),
    ("visa inc raises guidance", {"V"}),
    ("greg abbott signs bill in southern texas", set()),
    ("south korea semiconductor exports rise", set()),
    ("pineapple prices jump", set()),
])
def test_match(matcher, headline, tickers):
    assert matcher.match(headline) == tickers


def test_recent_headlines(tmp_path):
    path = tmp_path / "news.db"
    today = date.today()
    rows = [(f"https://x.com/{i}", "cnn", (today - timedelta(days=d)).isoformat(), text)
            for i, (d, text) in enumerate([
                (1, "nvidia unveils chip"), (2, "nvidia unveils chip"), (3, "nvidia sued"),
                (30, "nvidia old story"), (1, "pfizer drug approved")])]
    rows.append(("javascript:alert(1)", "cnn", today.isoformat(), "nvidia bad link"))
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE headlines (url, source, published, headline)")
        db.executemany("INSERT INTO headlines VALUES (?, ?, ?, ?)", rows)
    newest, found = recent_headlines(path, {"NVDA"})
    assert newest == today
    assert [h["headline"] for h in found["NVDA"]] == ["nvidia unveils chip", "nvidia sued"]
    assert set(found) == {"NVDA"}


def test_missing_database(tmp_path):
    assert recent_headlines(tmp_path / "none.db", {"NVDA"}) == (None, {})
