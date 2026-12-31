"""Saving analyst forecasts and rating changes."""
import sqlite3
from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd

from data import analysts

TODAY = date(2026, 12, 31)


def _raw(value):
    return {"raw": value}


def _trend(current=2.0):
    return [{"period": "0q", "endDate": "2026-12-31",
             "epsTrend": {"current": _raw(current), "7daysAgo": _raw(1.9), "30daysAgo": {}},
             "earningsEstimate": {"low": _raw(1.5), "high": _raw(2.5), "numberOfAnalysts": _raw(9)},
             "revenueEstimate": {"avg": _raw(100.0)},
             "epsRevisions": {"upLast30days": _raw(0), "downLast30days": _raw(3)}},
            {"period": "+5y", "endDate": None}]


def test_forecasts_are_dated_when_they_were_valid():
    now, week = analysts.parse_estimates("A", _trend(), TODAY)
    assert now == ("A", "2026-12-31", "q", "2026-12-31", 2.0, 1.5, 2.5, 9, 100.0, 0, 3, 1)
    assert week == ("A", "2026-12-31", "q", "2026-12-24", 1.9, *[None] * 6, 0)


def test_missing_price_targets_are_not_zero():
    raw = pd.DataFrame([{"Firm": "X", "ToGrade": "Buy", "FromGrade": "", "Action": "init",
                         "currentPriceTarget": 50.0, "priorPriceTarget": 0.0}],
                       index=[pd.Timestamp("2026-12-01 09:00")])
    assert analysts.parse_ratings("A", raw, TODAY) == [
        ("A", "2026-12-01T09:00:00", "X", "Buy", None, "init", 50.0, None, "2026-12-31")]


def test_saved_days_are_kept_and_not_fetched_twice(tmp_path):
    path = tmp_path / "a.db"
    today = datetime.now(timezone.utc).date()
    week_ago = today - timedelta(days=7)
    with sqlite3.connect(path) as db:
        db.executescript(analysts._SCHEMA)
        db.executemany(f"INSERT INTO estimates VALUES ({','.join('?' * 12)})",
                       analysts.parse_estimates("A", _trend(current=5.0), week_ago)[:1])
    fetched = (analysts.parse_estimates("A", _trend(), today), [])
    with patch.object(analysts, "_fetch", return_value=fetched) as fetch:
        assert analysts.save_analysts(["A"], path) == {"estimates": 1, "ratings": 0}
        assert analysts.save_analysts(["A"], path) == {"estimates": 0, "ratings": 0}
    assert fetch.call_count == 1
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT eps FROM estimates WHERE as_of = ?",
                          (week_ago.isoformat(),)).fetchone() == (5.0,)
