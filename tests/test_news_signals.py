"""The news job's inputs and live log."""
import sqlite3

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from news_signals import company_mentions, read_headlines
from prediction.news_patterns import CASE_COLUMNS
from storage.orm_models import Base
from storage.repository import NewsCaseRepository
from ui.pages import news_events
from ui.pages.news_events import live_record, verdict


def _case(result, days=7):
    return pd.DataFrame([("company", "NVDA", pd.Timestamp("2027-01-05"), days, 1, "detail", result, 0.01)],
                        columns=CASE_COLUMNS)


def test_cases_are_logged_once_and_completed_later():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        repo = NewsCaseRepository(db)
        assert repo.sync(_case(np.nan)) == 1
        assert repo.all()[0]["result"] is None
        assert live_record(repo.all(), "company", 7) == {"n": 0, "waiting": 1, "lead": None}
        assert repo.sync(_case(0.03)) == 0
        assert repo.sync(_case(0.99)) == 0                   # a known result is never rewritten
        assert len(repo.all()) == 1 and repo.all()[0]["result"] == 0.03
        assert live_record(repo.all(), "company", 7)["lead"] == 0.03 - 0.01


def test_read_headlines(tmp_path):
    since = pd.Timestamp("2027-01-01")
    assert read_headlines(tmp_path / "none.db", since).empty
    with sqlite3.connect(tmp_path / "news.db") as db:
        db.execute("CREATE TABLE headlines (url, source, published, headline)")
        db.executemany("INSERT INTO headlines VALUES (?, 'cnn', ?, ?)", [
            ("https://a", "2027-01-02", "nvidia soars"), ("https://b", "2027-01-02", "nvidia soars"),
            ("https://c", "2026-12-01", "nvidia old")])
    rows = read_headlines(tmp_path / "news.db", since)
    assert list(rows["url"]) == ["https://a"]
    assert list(company_mentions(rows)["ticker"]) == ["NVDA"]


def test_verdicts():
    good = {"n": 50, "low": 0.001, "high": 0.02}
    assert verdict(good) == "Held up"
    assert verdict({**good, "low": -0.001}) == verdict({**good, "low": -0.001, "n": 9}) == "Not reliable"
    assert verdict({**good, "n": 9}) == verdict({**good, "low": None}) == "Too few cases"
    assert verdict({"n": 0}) == "No cases yet"


@pytest.mark.parametrize("until, warned", [("2027-01-05", False), ("2027-01-04", True), (None, True)])
def test_old_headlines_show_the_command(monkeypatch, until, warned):
    shown = []
    monkeypatch.setattr(news_events.st, "caption", lambda text: None)
    monkeypatch.setattr(news_events.st, "warning", shown.append)
    news_events._freshness({"bar_at": "2027-01-05", "news_until": until})
    assert len(shown) == warned
    assert all("scripts/collect_news.py && .venv/bin/python news_signals.py" in text for text in shown)
