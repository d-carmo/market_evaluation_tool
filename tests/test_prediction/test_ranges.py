"""Usual price ranges."""
import numpy as np
import pandas as pd
import pytest

from prediction.ranges import usual_range


@pytest.mark.parametrize("market_type, bars", [("stock", 252 / 365), ("crypto", 1.0)])
def test_about_four_in_five_outcomes_fall_inside(market_type, bars):
    rng = np.random.default_rng(0)
    prices = pd.Series(100 * np.exp(rng.normal(0, 0.02, 6000).cumsum()))
    ahead, inside = round(30 * bars), []
    for i in range(100, len(prices) - ahead, 7):
        low, high = usual_range(prices[:i], market_type, 30)
        inside.append(low <= prices[i - 1 + ahead] <= high)
    assert 0.75 < np.mean(inside) < 0.92


def test_no_range_without_enough_prices():
    assert usual_range(pd.Series([1.0, 2.0]), "stock", 7) is None
    assert usual_range(pd.Series([5.0] * 100), "stock", 7) is None
