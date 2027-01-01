"""The chance of a higher price shown with every forecast."""
import numpy as np
import pandas as pd
import pytest

from prediction.odds import _MARKET, chance_up
from ui.formatting import trend_and_probability


def _prices(values, freq="D"):
    return pd.Series(values, index=pd.date_range("2015-01-01", periods=len(values), freq=freq), dtype=float)


def test_without_history_it_is_the_markets_share():
    assert chance_up(_prices([]), "stock", 7) == _MARKET["stock"][7]
    assert chance_up(_prices([1.0, 2.0]), "crypto", 30) == _MARKET["crypto"][30]


def test_own_record_moves_it_only_part_of_the_way():
    rising, falling = _prices(np.arange(1, 1001)), _prices(np.arange(1000, 0, -1))
    usual = _MARKET["stock"][7]
    assert usual < chance_up(rising, "stock", 7) < 0.7
    assert 0.35 < chance_up(falling, "stock", 7) < usual


def test_unchanged_prices_do_not_count():
    assert chance_up(_prices([1.0] * 500), "crypto", 3) == _MARKET["crypto"][3]


def test_only_the_last_five_years_count():
    old_fall, recent_rise = np.arange(5000, 1000, -1), np.arange(1000, 1000 + 5 * 365)
    whole = _prices(np.concatenate([old_fall, recent_rise]))
    assert chance_up(whole, "crypto", 7) == chance_up(whole.tail(5 * 365), "crypto", 7)


def test_days_are_calendar_days():
    weekdays = _prices([1, 1, 1, 1, 1, 2, 2, 2], freq="B")
    rose = sum(weekdays.iloc[weekdays.index.searchsorted(d + pd.Timedelta(days=3))] > weekdays[d]
               for d in weekdays.index if d + pd.Timedelta(days=3) <= weekdays.index[-1])
    assert rose > 0
    assert chance_up(weekdays, "stock", 3) == pytest.approx((rose + _MARKET["stock"][3] * 3000) / (rose + 3000))


@pytest.mark.parametrize("chance, shown", [(0.55, ("UP", "55%")), (0.44, ("DOWN", "56%")),
                                           (0.498, ("DOWN", "50%")), (None, ("—", "—"))])
def test_trend_and_probability(chance, shown):
    assert trend_and_probability(chance) == shown
