"""Forward-return labels measured the same way predictions are scored.

A forecast for horizon ``h`` made on bar date ``D`` is judged at the first bar
on or after calendar date ``D + h``. Training labels, the simulator and the live
evaluator all follow this rule.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd


def bar_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Bar index as timezone-naive UTC calendar dates."""
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    return index.normalize()


def forward_returns(close: pd.Series, horizon: int) -> pd.Series:
    """Return from each bar to the first bar on/after date + horizon days.

    NaN when that bar does not exist yet, or when either price is not positive.
    """
    dates = bar_dates(close.index)
    target = np.searchsorted(dates.values, (dates + pd.Timedelta(days=horizon)).values)
    prices = close.to_numpy(dtype=float)
    prices = np.where(prices > 0, prices, np.nan)

    out = np.full(len(prices), np.nan)
    known = target < len(prices)
    out[known] = prices[target[known]] / prices[known] - 1.0
    return pd.Series(out, index=close.index)


def last_bar_date(data) -> datetime:
    """Date of the most recent bar in an EnrichedData, as a naive datetime."""
    return bar_dates(data.df.index)[-1].to_pydatetime()
