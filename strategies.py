#!/usr/bin/env python3
"""Update the Strategies tab: test every strategy, list its holdings, value the companies.

Runs after `suggestions.py`, whose 7-day ranking it uses. By hand:  python strategies.py
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from sqlalchemy.orm import Session

from config import AppConfig, load_config
from data import fetch_all
from data.accounts import load_accounts
from data.cache import DataCache
from data.exceptions import MLError
from data.models import MarketData
from prediction import crypto_strategies as crypto
from prediction import strategies as st
from prediction.ranking import BLOCKS, TRADING_COST, RankingModel, _block_range
from storage.repository import PaperRepository, SuggestionRepository, TickerRepository
from suggestions import load_companies, load_universe

logger = logging.getLogger(__name__)

REPORT_FILE = "strategies.json"
INDEX, BILLS, VIX, BILL_RATE = "SPY", "CASH", "^VIX", "^IRX"
FUNDS = {"MTUM": "momentum", "QUAL": "quality_value", "VLUE": "quality_value"}
REBOUND_DAYS, REBOUND_BLOCK = 7, "spread"
SHORTLIST, SHORTLIST_PER_SECTOR = 10, 3      # for people who will not buy all 30
ODDS_YEARS = 5                   # odds count these most recent years first
CRYPTO_ODDS_YEARS = 1            # crypto changes faster
_ODDS_FROM = pd.Timestamp("2017-01-01")   # the stock ranking was tested from here
_FIRST_MONTH = "2012-01-01"      # a year of prices is needed first
_NOBODY_BEFORE = pd.Timestamp("1900-01-01")


def update_strategies(db: Session, config: AppConfig) -> dict:
    """Recompute everything the tab shows and save it. Returns the report."""
    cache_dir = Path(".cache")
    members, companies = load_universe(), load_companies()
    watchlist = {t for t, m in TickerRepository(db).get_all_active().items() if m == "stock"}
    symbols = sorted(watchlist | set(members))
    data = fetch_all(dict.fromkeys(symbols, "stock"), config.suggestion_history_days,
                     DataCache(cache_dir, config.cache_ttl_hours), config.max_fetch_workers)
    if len(data) < 60:
        raise MLError(f"strategies need prices for more stocks, got {len(data)}")
    opens, closes = _wide(data, "open"), _wide(data, "close")
    closes = closes[closes.notna().sum(axis=1) >= len(data) / 5]
    opens = opens.reindex(closes.index)
    sectors = {t: c["sector"] for t, c in companies.items()}
    market = st.Market(opens, closes, {t: d for t, d in members.items() if t in closes}, sectors)
    filings, prices = load_accounts([t for t in symbols if t in closes], cache_dir)
    funds = _index_prices(cache_dir)

    months = market.month_ends()
    months = months[months >= _FIRST_MONTH]
    today = closes.index[-1]
    grid = st.measures(market, filings, prices, months)
    now = _today(market, filings, prices, months, today, watchlist)
    light = st.market_light(funds[f"{INDEX} close"].dropna(), funds[f"{VIX} close"].dropna())

    returns, average = _monthly(market, grid, funds, light, config)
    window = returns["rebound"].index
    index = returns["index"]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "bar_at": str(today.date()),
        "strategies": [
            {"name": name, "recent": st.result(r.reindex(window).dropna(), index, average.get(name)),
             "longest": st.result(r, index, average.get(name))} for name, r in returns.items()],
        "funds": [{"ticker": f, "strategy": s, **st.result(_fund(funds, f, months), index)}
                  for f, s in FUNDS.items()],
        "monthly": {"month": [str(d.date()) for d in window],
                    **{n: [_number(v) for v in r.reindex(window)] for n, r in returns.items()}},
        "light": _light_report(light, funds, config),
        "valuation_test": _valuation_test(grid, market, index, average["momentum"]),
        "companies": _company_rows(now, companies, members, watchlist),
    }
    holdings = _holdings(now[now["member"]], light, SuggestionRepository(db))
    report["holdings"] = holdings
    report["shortlists"] = _shortlists(grid, now[now["member"]], market, index)
    bills = funds[f"{BILL_RATE} close"].reindex(index.index, method="ffill").shift(1) / 100 / 12
    report["monthly"]["cash"] = [_number(v) for v in bills.reindex(window)]
    all_opens, all_closes = _with_funds(opens, funds, "open"), _with_funds(closes, funds, "close")
    coin_odds = {}
    coin_opens, coin_closes = _coin_prices(db, config)
    if coin_closes is not None:
        rate = funds[f"{BILL_RATE} close"].reindex(index.index, method="ffill") / 100 / 12
        coin_returns = crypto.monthly(coin_opens, coin_closes, index.index, rate)
        coin_odds = {d: crypto.every_start(coin_opens, coin_closes, d, rate) for d in config.horizons}
        report["crypto"] = crypto.report(coin_closes, coin_returns, index)
        report["monthly"].update({n: [_number(v) for v in r.reindex(window)]
                                  for n, r in coin_returns.items()})
        report["crypto"]["holdings"] = crypto.holdings(coin_closes, BILLS)
        holdings = {**holdings, **report["crypto"]["holdings"]}
        # Coins trade every day; paper portfolios are valued on stock market days
        coins = list(set(crypto.STRATEGIES.values()))
        all_opens = all_opens.join(coin_opens[coins])
        all_closes = all_closes.join(coin_closes[coins])
    report["paper"] = _paper(PaperRepository(db), holdings, today, all_opens, all_closes)
    report["odds"] = _odds(returns, coin_odds, holdings, today, config)
    path = Path(config.model_dir) / REPORT_FILE
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, allow_nan=False))
    os.replace(temp, path)
    return report


def load_report(config: AppConfig) -> dict | None:
    path = Path(config.model_dir) / REPORT_FILE
    return json.loads(path.read_text()) if path.exists() else None


# ── Prices ────────────────────────────────────────────────────────────────────

def _wide(data: dict[str, MarketData], column: str) -> pd.DataFrame:
    return pd.DataFrame({
        t: pd.Series(d.df[column].to_numpy(), index=d.df.index.tz_convert(None).normalize())
        for t, d in data.items()}).sort_index()


def _coin_prices(db: Session, config: AppConfig) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Prices of Bitcoin, Ethereum and the coins on the watchlist; None if unavailable."""
    coins = {t for t, m in TickerRepository(db).get_all_active().items() if m == "crypto"}
    needed = {crypto.BITCOIN, crypto.ETHEREUM}
    data = fetch_all(dict.fromkeys(sorted(coins | needed), "crypto"), config.historical_days_crypto,
                     DataCache(Path(".cache"), config.cache_ttl_hours), config.max_fetch_workers)
    if not needed <= set(data):
        logger.warning("Crypto strategies skipped: no Bitcoin or Ethereum prices")
        return None, None
    return _wide(data, "open"), _wide(data, "close")


def _index_prices(cache_dir: Path) -> pd.DataFrame:
    """Full history of the index fund, comparison funds, volatility and bill rate."""
    path = cache_dir / "index_prices.parquet"
    columns = {}
    for ticker in (INDEX, *FUNDS, VIX, BILL_RATE):
        raw = yf.Ticker(ticker).history(period="max", auto_adjust=True)
        if raw.empty:
            break
        raw.index = raw.index.tz_localize(None).normalize()
        columns[f"{ticker} open"], columns[f"{ticker} close"] = raw["Open"], raw["Close"]
    else:
        table = pd.DataFrame(columns).sort_index()
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path)
        return table
    if not path.exists():
        raise MLError("index prices unavailable")
    logger.warning("Index prices unavailable; using the last saved ones")
    return pd.read_parquet(path)


def _with_funds(frame: pd.DataFrame, funds: pd.DataFrame, column: str) -> pd.DataFrame:
    """Stock prices plus the index fund and cash that earns the bill rate."""
    rate = funds[f"{BILL_RATE} close"].reindex(frame.index, method="ffill").fillna(0)
    cash = (1 + rate / 100 / 252).cumprod()
    return frame.assign(**{BILLS: cash, INDEX: funds[f"{INDEX} {column}"].reindex(frame.index)})


# ── Test ──────────────────────────────────────────────────────────────────────

def _fund(funds: pd.DataFrame, ticker: str, months: pd.DatetimeIndex) -> pd.Series:
    opens = funds[[f"{ticker} open"]].dropna()
    held = {m: [f"{ticker} open"] for m in months if m > opens.index[0]}
    return st.monthly_returns(held, opens, cost=0)


def _monthly(market: st.Market, grid: pd.DataFrame, funds: pd.DataFrame, light: pd.Series,
             config: AppConfig) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
    """Monthly returns per strategy, and of the average stock each could have bought."""
    days = funds[f"{INDEX} close"].dropna().index.to_series()
    months = pd.DatetimeIndex(days.groupby(days.dt.to_period("M")).max()[:-1])
    index = _fund(funds, INDEX, months)
    rate = funds[f"{BILL_RATE} close"].reindex(months, method="ffill") / 100 / 12
    rising = (light != "red").reindex(months).dropna()
    everyone = st.monthly_returns(
        grid.groupby("date")["ticker"].apply(list).to_dict(), market.opens, cost=0)

    model = RankingModel(Path(config.model_dir), REBOUND_DAYS)
    if model.report() is None:
        raise MLError("strategies need the 7-day ranking; run suggestions.py first")
    periods = model.periods()
    periods.index = periods.index + pd.Timedelta(days=REBOUND_DAYS)
    returns = {
        "index": index,
        "momentum": st.monthly_returns(st.best(grid, "rank_momentum"), market.opens),
        "quality_value": st.monthly_returns(st.best(grid, "rank_quality_value"), market.opens),
        "trend": st.trend_returns(index[index.index > rising.index[0]], rate.shift(1), rising),
        "rebound": _every_start(periods, periods[REBOUND_BLOCK] - TRADING_COST, months),
    }
    average = {"momentum": everyone, "quality_value": everyone,
               "rebound": _every_start(periods, periods["average"], months)}
    return returns, average


def _every_start(periods: pd.DataFrame, returns: pd.Series, months: pd.DatetimeIndex) -> pd.Series:
    """Monthly return averaged over every weekday the strategy could have started on."""
    chains = [st.chain_to_months(r, months) for _, r in returns.groupby(periods["start"])]
    return pd.concat(chains, axis=1).mean(axis=1)


def _odds(returns: dict[str, pd.Series], coins: dict[int, dict[str, pd.Series]], holdings: dict,
          today: pd.Timestamp, config: AppConfig) -> list[dict]:
    """Chance of a gain, and of beating the index fund, for everything one could buy per period."""
    out = []

    def add(days: int, name: str, mine: pd.Series, index: pd.Series, years: int, longest_from: pd.Timestamp,
            block_days: int = 180, trusted: bool = True) -> None:
        now = st.odds(mine[mine.index >= today - pd.DateOffset(years=years)], index, block_days)
        ever = st.odds(mine[mine.index >= longest_from], index, block_days)
        if now and ever:
            # A lead must hold over both spans, so that great early years cannot vouch for today
            proven = trusted and name != "index" and now["lead_low"] > 0 and ever["lead_low"] > 0
            out.append({"days": days, "name": name, "years": years, "in_cash": holdings.get(name) == [BILLS],
                        "proven": bool(proven), "recent": now, "longest": ever})

    for days in config.horizons:
        model = RankingModel(Path(config.model_dir), days)
        if model.report() is None:
            continue
        periods = model.periods()
        index = periods["index"]
        add(days, "index", index, index, ODDS_YEARS, _ODDS_FROM)
        for name, report in {"picks": model.report(), **model.block_reports()}.items():
            add(days, name, periods[name] - TRADING_COST, index, ODDS_YEARS, _ODDS_FROM,
                trusted=report.verdict == "proven")
        for name, mine in coins.get(days, {}).items():
            add(days, name, mine, index, CRYPTO_ODDS_YEARS, today - pd.DateOffset(years=ODDS_YEARS), block_days=60)
    for name, mine in returns.items():
        if name != "index":
            add(30, name, mine, returns["index"], ODDS_YEARS, _ODDS_FROM)
    return out


def _light_report(light: pd.Series, funds: pd.DataFrame, config: AppConfig) -> dict:
    close = funds[f"{INDEX} close"].dropna()
    ahead = (close.shift(-21) / close - 1).dropna()
    periods = RankingModel(Path(config.model_dir), REBOUND_DAYS).periods()
    lead = periods[REBOUND_BLOCK] - periods["index"]
    then = light.reindex(lead.index, method="ffill")
    states = []
    for colour in ("green", "amber", "red"):
        after, weeks = ahead[light.reindex(ahead.index) == colour], lead[then == colour]
        states.append({
            "light": colour, "share": float((light == colour).mean()),
            "next_month": float(after.mean()), "chance_up": float((after > 0).mean()),
            "bad_month": float(after.quantile(0.05)), "block_weeks": round(len(weeks) / periods["start"].nunique()),
            "block_lead": float(weeks.mean()) if len(weeks) else None,
            "block_range": list(_block_range(weeks)) if len(weeks) else None})
    average = close.rolling(200).mean()
    return {"now": light.iloc[-1], "since": str(light[light != light.iloc[-1]].index[-1].date()),
            "index_vs_average": float(close.iloc[-1] / average.iloc[-1] - 1),
            "vix": float(funds[f"{VIX} close"].dropna().iloc[-1]),
            "tested_from": str(light.index[0].date()), "states": states}


def _valuation_test(grid: pd.DataFrame, market: st.Market, index: pd.Series,
                    average: pd.Series) -> list[dict]:
    """What companies went on to earn after being labelled."""
    grid = grid[grid["date"] >= "2015-01-01"]      # most have enough history from here
    out = []
    for label in ("Undervalued", "Fair", "Mixed", "Overvalued"):
        held = grid[grid["valuation"] == label].groupby("date")["ticker"].apply(list).to_dict()
        out.append({"valuation": label,
                    **st.result(st.monthly_returns(held, market.opens), index, average)})
    return out


# ── Today ─────────────────────────────────────────────────────────────────────

def _today(market: st.Market, filings: pd.DataFrame, prices: pd.DataFrame,
           months: pd.DatetimeIndex, today: pd.Timestamp, watchlist: set[str]) -> pd.DataFrame:
    """Measures of members and watchlist stocks; ranks are among index members."""
    recent = months[-st._HISTORY_MONTHS:].append(pd.DatetimeIndex([today])).unique()
    everyone = {**{t: _NOBODY_BEFORE for t in watchlist if t in market.closes}, **market.members}
    wide = st.measures(st.Market(market.opens, market.closes, everyone, market.sectors),
                       filings, prices, recent)
    now = wide[wide["date"] == today].copy()
    now["member"] = now["ticker"].isin(market.members)
    ranks = [c for c in now if c.startswith("rank_")]
    now.loc[now["member"], ranks] = now.loc[now["member"], ranks].rank(pct=True)
    return now


def _holdings(now: pd.DataFrame, light: pd.Series, suggested: SuggestionRepository) -> dict:
    """What each strategy would hold today, best first."""
    block = [r.ticker for r in suggested.latest(REBOUND_DAYS)
             if REBOUND_BLOCK in (r.blocks or "").split(",")]
    return {
        "index": [INDEX],
        "momentum": next(iter(st.best(now, "rank_momentum").values()), []),
        "quality_value": next(iter(st.best(now, "rank_quality_value").values()), []),
        "trend": [BILLS if light.iloc[-1] == "red" else INDEX],
        "rebound": block,
    }


def _shortlists(grid: pd.DataFrame, now: pd.DataFrame, market: st.Market, index: pd.Series) -> dict:
    """Today's ten best stocks per stock-picking strategy, and how such a short list tested."""
    out = {}
    for name in ("momentum", "quality_value"):
        rule = (f"rank_{name}", SHORTLIST, SHORTLIST_PER_SECTOR)
        out[name] = {"tickers": next(iter(st.best(now, *rule).values()), []),
                     "tested": st.result(st.monthly_returns(st.best(grid, *rule), market.opens), index)}
    return out


def _company_rows(now: pd.DataFrame, companies: dict, members: dict, watchlist: set[str]) -> list[dict]:
    rows = []
    typical = now[now["earnings_yield"] > 0].groupby("sector")["earnings_yield"].median()
    for r in now.itertuples():
        rows.append({
            "ticker": r.ticker, "name": companies.get(r.ticker, {}).get("name", r.ticker),
            "sector": r.sector, "in_watchlist": r.ticker in watchlist, "in_index": r.member,
            "price": float(r.close), "valuation": r.valuation,
            # A yield 25% above usual means a price 20% below usual
            "price_vs_peers": _number(1 / (1 + r.gap_peers) - 1),
            "price_vs_history": _number(1 / (1 + r.gap_history) - 1),
            "pe": _number(1 / r.earnings_yield) if r.earnings_yield > 0 else None,
            "pe_sector": _number(1 / typical[r.sector])
            if r.sector != "Unknown" and r.sector in typical.index else None,
            "quality_rank": _number(r.rank_quality), "momentum_rank": _number(r.rank_momentum),
            "momentum": _number(r.momentum),
            "above_trend": None if pd.isna(r.above_trend) else bool(r.above_trend),
        })
    return sorted(rows, key=lambda r: r["ticker"])


def _number(value: float) -> float | None:
    return float(value) if value is not None and np.isfinite(value) else None


# ── Paper portfolios ──────────────────────────────────────────────────────────

def _paper(repo: PaperRepository, holdings: dict[str, list[str]], today: pd.Timestamp,
           opens: pd.DataFrame, closes: pd.DataFrame) -> dict:
    """Renew what is due, then value every portfolio since it started."""
    for name, tickers in holdings.items():
        if tickers and _due(name, repo.last_formed(name), today):
            repo.add(name, today.to_pydatetime(), tickers)
    values = {name: paper_value(formed, opens, closes, crypto.CRYPTO_COST if name in crypto.STRATEGIES
                                else TRADING_COST) for name, formed in repo.all().items()}
    table = pd.DataFrame({n: v for n, v in values.items() if len(v)})
    started = min((min(f) for f in repo.all().values()), default=None)
    return {"started": started and str(started.date()), "date": [str(d.date()) for d in table.index],
            **{n: [_number(v) for v in table[n]] for n in table}}


def _due(name: str, last: pd.Timestamp | None, today: pd.Timestamp) -> bool:
    if last is None:
        return True
    if name in ("index", "bitcoin", "ethereum"):
        return False
    if name == "rebound":
        return (today - last).days >= REBOUND_DAYS
    return today.to_period("M") != last.to_period("M")


def paper_value(formed: dict[pd.Timestamp, list[str]], opens: pd.DataFrame,
                closes: pd.DataFrame, cost: float = TRADING_COST) -> pd.Series:
    """Daily value of 1 invested at the first open after the first formation, after costs."""
    days = sorted(formed)
    starts = [int(opens.index.searchsorted(d, side="right")) for d in days] + [len(opens)]
    opens, closes = opens.ffill(), closes.ffill()
    parts, value, before = [], 1.0, set()
    for day, i, j in zip(days, starts, starts[1:]):
        held = [t for t in formed[day] if t in closes]
        if i >= len(opens) or not held:
            break
        value *= 1 - cost * len(set(held) - before) / len(held)
        bought = opens[held].iloc[i]
        parts.append(value * (closes[held].iloc[i:j] / bought).mean(axis=1))
        if j < len(opens):
            value *= float((opens[held].iloc[j] / bought).mean())
        before = set(held)
    return pd.concat(parts) if parts else pd.Series(dtype=float)


def main() -> None:
    from storage.session import get_session, init_db
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    config = load_config()
    init_db(config.db_url)
    db = next(get_session())
    try:
        report = update_strategies(db, config)
        print(f"Tested {len(report['strategies'])} strategies, valued {len(report['companies'])} companies")
    finally:
        db.close()


if __name__ == "__main__":
    main()
