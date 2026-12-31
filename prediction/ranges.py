"""The price range that about 4 in 5 outcomes stay within, given how much a price moves now.

It shows risk and says nothing about direction. Tested on 2017-2026 (crypto 2019-2026) with
only earlier data for each year, it held 79 to 81% of outcomes at 3, 7 and 30 days; 76 to 82%
in single years for stocks, 68 to 87% for coins at 30 days. The earlier bands held 59 to 80%.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from data.models import PredictionResult
from prediction.base import round_price

_BARS = 30        # recent daily moves that set the width
# Days ahead -> lowest and highest tenth of past moves, in typical moves for that period
_STOCK = {3: (-1.27, 1.34), 7: (-1.22, 1.31), 30: (-1.21, 1.43)}
_CRYPTO = {3: (-1.18, 1.26), 7: (-1.22, 1.34), 30: (-1.36, 1.66)}


def usual_range(closes: pd.Series, market_type: str, days: int) -> tuple[float, float] | None:
    """Low and high price `days` ahead, or None without enough prices."""
    closes = closes[closes > 0].dropna()
    vol = np.log(closes).diff().tail(_BARS).std()
    if len(closes) <= _BARS or not vol > 0:
        return None
    crypto = market_type == "crypto"
    limits = _CRYPTO if crypto else _STOCK          # commodities behaved like stocks
    low, high = limits[min(limits, key=lambda d: abs(d - days))]
    move = vol * np.sqrt(days if crypto else max(1.0, days * 252 / 365))
    now = float(closes.iloc[-1])
    return now * float(np.exp(low * move)), now * float(np.exp(high * move))


def with_usual_ranges(result: PredictionResult, closes: pd.Series, market_type: str) -> PredictionResult:
    """The same forecasts with tested ranges instead of the model's own bands."""
    def update(forecast):
        limits = forecast and usual_range(closes, market_type, forecast.horizon_days)
        if not limits:
            return forecast
        low, high = limits
        return replace(forecast, low=round_price(low), high=round_price(high),
                       mid=min(max(forecast.mid, round_price(low)), round_price(high)))
    return replace(result, short_forecast=update(result.short_forecast),
                   long_forecast=update(result.long_forecast),
                   extended_forecast=update(result.extended_forecast))
