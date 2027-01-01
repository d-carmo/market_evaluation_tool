"""How likely a price is to be higher after a number of days, as a percentage that comes true.

It counts how often this ticker's price rose over that many days in the past, pulled strongly
towards how often its whole market did: a single ticker's own record is mostly luck.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from data.models import PredictionResult

# Share of periods that ended higher: S&P 500 stocks and coins 2022-2026, commodities 2023-2026.
# Five years gave probabilities closer to what happened than all history did (ACCURACY_PLAN.md).
_MARKET = {
    "stock": {3: 0.528, 7: 0.528, 30: 0.54},
    "crypto": {3: 0.488, 7: 0.472, 30: 0.46},
    "commodity": {3: 0.53, 7: 0.54, 30: 0.54},
}
_WEIGHT = 3000                                  # the market's share counts as this many past days
_BARS = {"crypto": 5 * 365}                     # days of the ticker's own past used: five years
_DEFAULT_BARS = 1255


def chance_up(closes: pd.Series, market_type: str, days: int) -> float:
    """Chance (0 to 1) that the price is higher `days` calendar days after the last one."""
    market = _MARKET.get(market_type, _MARKET["stock"])
    usual = market[min(market, key=lambda d: abs(d - days))]
    closes = closes[closes > 0].dropna().tail(_BARS.get(market_type, _DEFAULT_BARS))
    if not len(closes):
        return usual
    later = closes.index.searchsorted(closes.index + pd.Timedelta(days=days))
    known = later < len(closes)
    values = closes.to_numpy()
    moves = values[later[known]] - values[known]
    # Unchanged prices are left out: Yahoo rounds the smallest coins so much that half look flat
    rose, moved = np.count_nonzero(moves > 0), np.count_nonzero(moves)
    return float((rose + usual * _WEIGHT) / (moved + _WEIGHT))


def with_chances(result: PredictionResult, closes: pd.Series, market_type: str) -> PredictionResult:
    """The same forecasts, each with its chance of a higher price."""
    def update(forecast):
        return forecast and replace(
            forecast, chance_up=round(chance_up(closes, market_type, forecast.horizon_days), 4))
    return replace(result, short_forecast=update(result.short_forecast),
                   long_forecast=update(result.long_forecast),
                   extended_forecast=update(result.extended_forecast))
