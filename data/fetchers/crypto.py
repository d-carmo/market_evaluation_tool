import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

from data.exceptions import FetchError
from data.fetchers.base import AbstractFetcher
from data.models import MarketData
from data.normalizer import normalize

logger = logging.getLogger(__name__)


_OTHER_COIN = 20     # a daily price change by this factor means the symbol changed coins


def _same_coin(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Drop history from before the symbol was given to another coin.

    Yahoo reuses symbols: GRAM-USD was an unrelated token before Toncoin took the name.
    """
    change = (df["close"] / df["close"].shift(1)).fillna(1)
    jumps = np.flatnonzero((change > _OTHER_COIN) | (change < 1 / _OTHER_COIN))
    if len(jumps):
        logger.info("%s: ignoring prices before %s, from another coin", ticker,
                    df.index[jumps[-1]].date())
        df = df.iloc[jumps[-1]:]
    return df


class CryptoFetcher(AbstractFetcher):
    """Fetches cryptocurrency OHLCV data via yfinance (e.g. BTC-USD)."""

    def fetch(self, ticker: str, days: int) -> MarketData:
        try:
            raw = yf.Ticker(ticker).history(period=f"{days}d", auto_adjust=True)
        except Exception as exc:
            raise FetchError(f"yfinance fetch failed for {ticker}: {exc}") from exc

        if raw is None or raw.empty:
            raise FetchError(f"No data returned by yfinance for {ticker}")

        df = _same_coin(normalize(raw, source="yfinance_crypto", ticker=ticker), ticker)
        return MarketData(
            ticker=ticker,
            market_type="crypto",
            fetched_at=datetime.now(timezone.utc),
            source="yfinance_crypto",
            df=df,
        )

    def supports(self, ticker: str) -> bool:
        return ticker.endswith("-USD")
