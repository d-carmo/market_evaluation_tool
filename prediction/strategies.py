"""Long-term strategies tested side by side, all by the same rules.

Portfolios are chosen on the last trading day of a month, from index members and accounts
known that day, bought at the next open in equal parts and held for a month.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from prediction.ranking import TRADING_COST, _block_range

N_HOLDINGS = 30
_ACCOUNTS_MAX_AGE = pd.Timedelta(days=200)   # older accounts mean a report is missing
_HISTORY_MONTHS, _MIN_HISTORY = 60, 24       # a company's own usual valuation
_GAP = 0.20                                  # distance from usual that counts as mispriced
_MIN_PEERS = 5
_VIX_NERVOUS = 25
YIELDS = ("earnings_yield", "cash_yield", "book_yield")


@dataclass(frozen=True)
class Market:
    """Daily prices with one column per ticker, plus who was an index member when."""

    opens: pd.DataFrame
    closes: pd.DataFrame
    members: dict[str, pd.Timestamp]
    sectors: dict[str, str]

    def month_ends(self) -> pd.DatetimeIndex:
        """Last trading day of every finished month."""
        days = self.closes.index.to_series()
        last = days.groupby(days.dt.to_period("M")).max()
        return pd.DatetimeIndex(last[:-1])

    def members_on(self, day: pd.Timestamp) -> list[str]:
        prices = self.closes.loc[day]
        return [t for t, joined in self.members.items() if joined <= day and prices.get(t, 0) > 0]


# ── Company measures ──────────────────────────────────────────────────────────

def measures(market: Market, filings: pd.DataFrame, prices: pd.DataFrame,
             days: pd.DatetimeIndex) -> pd.DataFrame:
    """Momentum, quality and valuation of every member on each day, as known that day."""
    grid = pd.DataFrame([(d, t) for d in days for t in market.members_on(d)],
                        columns=["date", "ticker"])
    grid["sector"] = grid["ticker"].map(market.sectors).fillna("Unknown")
    row = market.closes.index.get_indexer(grid["date"])
    col = market.closes.columns.get_indexer(grid["ticker"])
    close = market.closes.to_numpy()
    grid["close"] = close[row, col]

    def past(bars: int) -> np.ndarray:
        return np.where(row >= bars, close[np.maximum(row - bars, 0), col], np.nan)

    grid["momentum"] = past(21) / past(252) - 1          # skips the last month, which reverses
    average = market.closes.rolling(200, min_periods=200).mean().to_numpy()
    grid["above_trend"] = np.where(np.isnan(average[row, col]), np.nan,
                                   grid["close"] > average[row, col])

    # Accounts count from the day after filing
    known = filings.assign(date=filings["filed"] + pd.Timedelta(days=1)).sort_values("date")
    grid = pd.merge_asof(grid.sort_values("date"), known, on="date", by="ticker",
                         tolerance=_ACCOUNTS_MAX_AGE)
    value = _undiluted_price(grid, market, prices) * grid["shares"]
    value = value.where(value > 0)
    grid["earnings_yield"] = grid["income"] / value
    grid["cash_yield"] = (grid["cash_flow"] / value).where(grid["sector"] != "Financials")
    grid["book_yield"] = grid["equity"] / value
    assets = grid["assets"].where(grid["assets"] > 0)
    grid["return_on_assets"] = grid["income"] / assets
    grid["cash_on_assets"] = grid["cash_flow"] / assets
    grid["own_funds"] = grid["equity"] / assets
    return _add_ranks(_add_valuation(grid.sort_values(["ticker", "date"], ignore_index=True)))


def _undiluted_price(grid: pd.DataFrame, market: Market, prices: pd.DataFrame) -> pd.Series:
    """Real share prices. Price history is adjusted for dividends, which lowers old prices."""
    real = prices.rename(columns={"date": "priced_on", "price": "real"}).assign(
        date=prices["date"]).sort_values("date")[["ticker", "date", "priced_on", "real"]]
    at = pd.merge_asof(grid[["date", "ticker"]], real, on="date", by="ticker")
    rows = market.closes.index.get_indexer(at["priced_on"].fillna(pd.Timestamp(0)), method="ffill")
    adjusted = market.closes.to_numpy()[rows, market.closes.columns.get_indexer(at["ticker"])]
    return pd.Series(np.where(rows >= 0, at["real"] / adjusted * grid["close"], np.nan),
                     index=grid.index)


def _add_valuation(grid: pd.DataFrame) -> pd.DataFrame:
    """How far below (+) or above (-) its usual price a company trades.

    Two yardsticks: the same measures at sector peers today, and at the company itself over
    the past five years. Only when both agree is it called under- or overvalued; "Mixed"
    means they disagree.
    """
    peers, own = [], []
    for name in YIELDS:
        y = grid[name].where(grid[name] > 0)
        by_sector = y.groupby([grid["date"], grid["sector"]])
        typical = by_sector.transform("median").where(by_sector.transform("count") >= _MIN_PEERS)
        peers.append(y / typical - 1)
        usual = y.groupby(grid["ticker"]).transform(
            lambda s: s.shift(1).rolling(_HISTORY_MONTHS, min_periods=_MIN_HISTORY).median())
        own.append(y / usual - 1)
    # A loss-making company has no earnings to value; that is not a sign of being cheap
    profitable = grid["earnings_yield"] > 0
    grid["gap_peers"] = pd.concat(peers, axis=1).median(axis=1).where(
        profitable & (grid["sector"] != "Unknown"))
    grid["gap_history"] = pd.concat(own, axis=1).median(axis=1).where(profitable)
    gaps = grid[["gap_peers", "gap_history"]]
    low, high = gaps.min(axis=1), gaps.max(axis=1)
    both = grid["gap_peers"].notna() & grid["gap_history"].notna()
    grid["valuation"] = np.select(
        [both & (low > _GAP), both & (high < -_GAP), both & (low >= -_GAP) & (high <= _GAP), both],
        ["Undervalued", "Overvalued", "Fair", "Mixed"], default="Unknown")
    return grid


def _add_ranks(grid: pd.DataFrame) -> pd.DataFrame:
    """Percentile ranks, 1 = best. Accounts are compared within a sector."""
    peers = grid.groupby(["date", "sector"])
    def score(names) -> pd.Series:
        return pd.concat([peers[n].rank(pct=True) for n in names], axis=1).mean(axis=1, skipna=True)
    grid["rank_momentum"] = grid.groupby("date")["momentum"].rank(pct=True)
    has_accounts = grid["earnings_yield"].notna() & (grid["sector"] != "Unknown")
    quality = score(["return_on_assets", "cash_on_assets", "own_funds"]).where(has_accounts)
    value = score(YIELDS).where(has_accounts)
    by_date = grid["date"]
    grid["rank_quality"] = quality.groupby(by_date).rank(pct=True)
    grid["rank_value"] = value.groupby(by_date).rank(pct=True)
    both = grid["rank_quality"] + grid["rank_value"]
    grid["rank_quality_value"] = both.groupby(by_date).rank(pct=True)
    return grid


def best(grid: pd.DataFrame, rank: str, n: int = N_HOLDINGS,
         per_sector: int | None = None) -> dict[pd.Timestamp, list[str]]:
    """The n best tickers by a rank on every date, at most `per_sector` from one sector."""
    ranked = grid.dropna(subset=[rank]).sort_values(["date", rank], ascending=[True, False])
    if per_sector:
        ranked = ranked[ranked.groupby(["date", "sector"]).cumcount() < per_sector]
    return ranked.groupby("date").head(n).groupby("date")["ticker"].apply(list).to_dict()


# ── Test ──────────────────────────────────────────────────────────────────────

def monthly_returns(holdings: dict[pd.Timestamp, list[str]], opens: pd.DataFrame,
                    cost: float = TRADING_COST) -> pd.Series:
    """Return of each holding month, dated by its end, after costs on whatever is replaced."""
    filled = opens.ffill()
    days = sorted(holdings)
    out, before = {}, set()
    for start, end in zip(days, days[1:]):
        now = set(holdings[start])
        i, j = opens.index.searchsorted([start, end], side="right")
        if now and j < len(opens):
            held = sorted(now)
            change = (filled[held].iloc[j] / filled[held].iloc[i] - 1).mean()
            out[end] = change - cost * len(now - before) / len(now)
        before = now
    return pd.Series(out, dtype=float)


def trend_returns(index: pd.Series, bills: pd.Series, in_market: pd.Series,
                  cost: float = TRADING_COST) -> pd.Series:
    """Index returns while its trend was up at the start of the month, otherwise bills."""
    start = in_market.shift(1).reindex(index.index).eq(True)
    switched = start != start.shift(1, fill_value=True)
    return index.where(start, bills.reindex(index.index)) - switched * cost


def chain_to_months(periods: pd.Series, months: pd.DatetimeIndex) -> pd.Series:
    """Join short holding periods (dated by their end) into calendar months."""
    slot = months.searchsorted(periods.index)
    inside = slot < len(months)
    growth = (1 + periods[inside]).groupby(months[slot[inside]]).prod() - 1
    return growth.iloc[1:]     # the first month is incomplete


def result(returns: pd.Series, index: pd.Series, average: pd.Series | None = None) -> dict:
    """Growth, risk and lead of a strategy. Returns are fractions; the lead is per year."""
    both = pd.concat([returns, index], axis=1, join="inner").dropna()
    mine, base = both.iloc[:, 0], both.iloc[:, 1]
    value = (1 + mine).cumprod()
    yearly = (1 + both).groupby(both.index.year).prod() - 1
    full = yearly[both.groupby(both.index.year).size() >= 12]
    out = {
        "since": str((both.index[0] - pd.offsets.MonthBegin(1)).date()),
        "months": len(both),
        "growth": float(value.iloc[-1] ** (12 / len(both)) - 1),
        "worst_drop": float((value / value.cummax().clip(lower=1) - 1).min()),
        "worst_year": float(full.iloc[:, 0].min()) if len(full) else None,
        "months_up": float((mine > 0).mean()),
        "years_ahead": int((full.iloc[:, 0] > full.iloc[:, 1]).sum()),
        "years": len(full),
    }
    for name, other in (("index", base), ("average", average)):
        if other is None:
            continue
        lead = (mine - other).dropna()
        low, high = _block_range(lead, block_days=180)
        out[f"lead_{name}"] = [float(lead.mean() * 12), low * 12, high * 12]
    return out


def odds(returns: pd.Series, index: pd.Series, block_days: int = 180) -> dict | None:
    """How often an option gained and beat the index fund, per holding period after costs."""
    both = pd.concat([returns, index], axis=1, join="inner").dropna()
    if both.empty:
        return None
    mine, base = both.iloc[:, 0], both.iloc[:, 1]
    ahead = (mine > base).astype(float)
    low, high = _block_range(ahead, block_days)
    return {"lead_low": _block_range(mine - base, block_days)[0], "same": float((mine == base).mean()),
            "n": len(both), "gain": float((mine > 0).mean()), "beat": float(ahead.mean()),
            "beat_low": low, "beat_high": high, "average": float(mine.mean()),
            "lead": float((mine - base).mean()), "bad": float(mine.quantile(0.05))}


# ── Market light ──────────────────────────────────────────────────────────────

def market_light(index_close: pd.Series, vix: pd.Series) -> pd.Series:
    """green: rising and calm; amber: rising but nervous; red: below the 200-day average."""
    average = index_close.rolling(200).mean()
    vix = vix.reindex(index_close.index, method="ffill")
    light = np.select([index_close < average, vix > _VIX_NERVOUS], ["red", "amber"], "green")
    return pd.Series(light, index=index_close.index)[average.notna()]
