"""When the scheduled forecasts are next due."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from api import app

CONFIG = SimpleNamespace(analysis_refresh_hours=2)


def _due_in_minutes(ages_hours: dict[str, float], active: list[str]) -> float:
    now = datetime.now(timezone.utc)
    rows = [SimpleNamespace(ticker=t, generated_at=(now - timedelta(hours=h)).replace(tzinfo=None))
            for t, h in ages_hours.items()]
    with patch.object(app, "_get_tickers", return_value=dict.fromkeys(active, "stock")), \
         patch.object(app, "get_session", return_value=iter([SimpleNamespace(close=lambda: None)])), \
         patch("storage.repository.PredictionRepository.get_all_latest", return_value=rows):
        return (app._next_analysis(CONFIG) - now).total_seconds() / 60


@pytest.mark.parametrize("ages, active, minutes", [
    ({"A": 0.5, "B": 1.0}, ["A", "B"], 60),       # the oldest one decides
    ({"A": 0.5, "B": 20.0}, ["A", "B"], 1),       # stale: soon after the start
    ({"A": 0.5, "GONE": 500.0}, ["A"], 90),       # removed tickers do not count
    ({"A": 0.5}, ["A", "NEW"], 1),
])
def test_refresh_is_due_when_forecasts_are_old(ages, active, minutes):
    assert _due_in_minutes(ages, active) == pytest.approx(minutes, abs=0.1)
