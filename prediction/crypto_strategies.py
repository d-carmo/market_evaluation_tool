"""Holding or trend following Bitcoin and Ethereum, by the same rules as the stock strategies.

There is deliberately no test of a basket of coins: today's list holds the coins that
survived and soared, which makes any such result look far better than it was.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from prediction import strategies as st
from prediction.ranking import holding_returns

BITCOIN, ETHEREUM = "BTC-USD", "ETH-USD"
CRYPTO_COST = 0.002          # buying and selling once; coins cost more to trade than stocks
STRATEGIES = {"bitcoin": BITCOIN, "bitcoin_trend": BITCOIN,
              "ethereum": ETHEREUM, "ethereum_trend": ETHEREUM}
_HALVINGS = pd.to_datetime(["2016-07-09", "2020-05-11", "2024-04-20"])
_SHOCK = -0.08               # after a daily Bitcoin drop this big, other coins kept falling
_RANGE_DAYS = (3, 7, 30)
_SHARES = (0.0, 0.02, 0.05, 0.10, 0.20)


def above_average(close: pd.Series) -> pd.Series:
    """Whether a coin trades above its 200-day average."""
    close = close.dropna()
    average = close.rolling(200).mean()
    return (close > average)[average.notna()]


def monthly(opens: pd.DataFrame, closes: pd.DataFrame, months: pd.DatetimeIndex,
            bills: pd.Series) -> dict[str, pd.Series]:
    """Monthly returns of every crypto strategy. `bills` is the rate known at each month end."""
    out = {}
    for name, coin in STRATEGIES.items():
        listed = closes[coin].first_valid_index()
        held = st.monthly_returns({m: [coin] for m in months if m >= listed}, opens, CRYPTO_COST)
        if name.endswith("_trend"):
            up = above_average(closes[coin]).reindex(months).dropna()
            held = st.trend_returns(held[held.index > up.index[0]], bills.shift(1), up, CRYPTO_COST)
        out[name] = held
    return out


def every_start(opens: pd.DataFrame, closes: pd.DataFrame, days: int, bills: pd.Series) -> dict[str, pd.Series]:
    """Return of every crypto strategy over `days` days, for every possible day to start."""
    out = {}
    for name, coin in STRATEGIES.items():
        prices = pd.DataFrame({"open": opens[coin], "close": closes[coin]}).dropna()
        held = holding_returns(prices, days) - CRYPTO_COST
        if name.endswith("_trend"):
            up = above_average(closes[coin]).reindex(held.index)
            held = held.where(up.eq(True), bills.reindex(held.index, method="ffill") * days / 30).where(up.notna())
        out[name] = held.dropna()
    return out


def holdings(closes: pd.DataFrame, cash: str) -> dict[str, list[str]]:
    return {name: [cash if name.endswith("_trend") and not above_average(closes[coin]).iloc[-1] else coin]
            for name, coin in STRATEGIES.items()}


def report(closes: pd.DataFrame, returns: dict[str, pd.Series], index: pd.Series) -> dict:
    start = max(r.index[0] for r in returns.values())     # the same months for all
    same = {n: r[r.index >= start] for n, r in returns.items()}
    bitcoin = closes[BITCOIN].dropna()
    days = bitcoin.index
    since_halving = int((days[-1] - _HALVINGS[_HALVINGS <= days[-1]][-1]).days)
    recent = bitcoin.pct_change().tail(7)
    ranges = usual_ranges(closes)
    return {
        "strategies": [{"name": n, "recent": st.result(r, index)} for n, r in
                       {"index": index[index.index >= start], **same}.items()],
        "above_average": bool(above_average(bitcoin).iloc[-1]),
        "bitcoin_vs_average": float(bitcoin.iloc[-1] / bitcoin.tail(200).mean() - 1),
        "bitcoin_from_peak": float(bitcoin.iloc[-1] / bitcoin.max() - 1),
        "shock_on": str(recent.idxmin().date()) if recent.min() <= _SHOCK else None,
        "days_since_halving": since_halving,
        "same_stage": _same_stage(bitcoin, since_halving),
        "states": _states(bitcoin),
        "shares": _shares(index, returns, start),
        "coins": [{**_coin(t, closes[t].dropna(), bitcoin), "ranges": ranges.get(t)} for t in sorted(closes)],
    }


def usual_ranges(closes: pd.DataFrame) -> dict[str, list[dict]]:
    """Range that 4 in 5 moves of each coin stay within, given how much it moves now.

    Tested on 2019-2026 with only earlier data for each year, it held 80 to 81% of outcomes at
    3, 7 and 30 days (68 to 87% in single years at 30 days). It says nothing about direction.
    """
    logs = np.log(closes.where(closes > 0))
    vol = logs.diff().rolling(30).std()
    out: dict[str, list[dict]] = {}
    for days in _RANGE_DAYS:
        scale = vol * np.sqrt(days)
        moves = ((logs.shift(-days) - logs) / scale).stack().dropna()
        low, high = moves.quantile(0.1), moves.quantile(0.9)
        for coin in closes:
            now = scale[coin].dropna()
            if len(now):
                out.setdefault(coin, []).append({
                    "days": days, "low": float(np.expm1(low * now.iloc[-1])),
                    "high": float(np.expm1(high * now.iloc[-1]))})
    return out


def _states(close: pd.Series) -> list[dict]:
    above = above_average(close)
    ahead = (close.shift(-30) / close - 1).reindex(above.index).dropna()
    out = []
    for state in (True, False):
        after = ahead[above.reindex(ahead.index) == state]
        out.append({"above": state, "share": float((above == state).mean()),
                    "typical_month": float(after.median()), "chance_up": float((after > 0).mean()),
                    "bad_month": float(after.quantile(0.05))})
    return out


def _same_stage(close: pd.Series, days: int) -> list[dict]:
    """What Bitcoin did in the 180 days from this stage of earlier halving cycles."""
    out = []
    for halving in _HALVINGS[:-1]:
        i, j = close.index.searchsorted([halving + pd.Timedelta(days=d) for d in (days, days + 180)])
        if j < len(close):
            out.append({"halving": halving.year, "next_180_days": float(close.iloc[j] / close.iloc[i] - 1)})
    return out


def _shares(index: pd.Series, returns: dict[str, pd.Series], start: pd.Timestamp) -> list[dict]:
    """An index fund with a small part in Bitcoin, reset every month."""
    out = []
    for share in _SHARES:
        for name in ("bitcoin", "bitcoin_trend"):
            both = pd.concat([index, returns[name]], axis=1, join="inner").loc[start:]
            mixed = both.iloc[:, 0] * (1 - share) + both.iloc[:, 1] * share
            result = st.result(mixed, index)
            out.append({"strategy": name, "share": share, "growth": result["growth"],
                        "worst_drop": result["worst_drop"], "worst_year": result["worst_year"]})
    return out


def _coin(ticker: str, close: pd.Series, bitcoin: pd.Series) -> dict:
    change = pd.concat([close.pct_change(), bitcoin.pct_change()], axis=1, join="inner").tail(365)
    average = close.tail(200).mean() if len(close) >= 200 else np.nan
    def past(days: int) -> float | None:
        return float(close.iloc[-1] / close.iloc[-1 - days] - 1) if len(close) > days else None
    return {
        "ticker": ticker, "price": float(close.iloc[-1]), "month": past(30), "year": past(365),
        "vs_average": float(close.iloc[-1] / average - 1) if np.isfinite(average) else None,
        "from_peak": float(close.iloc[-1] / close.max() - 1),
        "worst_drop": float((close / close.cummax() - 1).min()),
        # How far the coin tends to move when Bitcoin moves 1%
        "moves_with_bitcoin": float(change.cov().iloc[0, 1] / change.iloc[:, 1].var())
        if len(change) > 60 else None,
    }
