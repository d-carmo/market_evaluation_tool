"""Company accounts from SEC filings, usable only from the day after each was filed.

Balances and 12-month totals are stored per filing, with the share count in the same split
basis as the stored prices, so market value can be computed for any past date.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)



def sec_headers() -> dict[str, str]:
    """The SEC asks automated tools for a contact address: SEC_CONTACT in .env."""
    contact = os.getenv("SEC_CONTACT", "").strip()
    return {"User-Agent": f"market-eval-research/1.0 {contact}".strip()}


_PAUSE = 0.15            # seconds between SEC requests; its limit is 10 per second
_FACTS = {               # first concept a filing reports wins
    "income": ("NetIncomeLoss", "ProfitLoss"),
    "cash_flow": ("NetCashProvidedByUsedInOperatingActivities",
                  "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
    "equity": ("StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
    "assets": ("Assets",),
    "shares": ("WeightedAverageNumberOfDilutedSharesOutstanding",
               "WeightedAverageNumberOfSharesOutstandingBasic",
               "WeightedAverageNumberOfShareOutstandingBasicAndDiluted"),
}
_TOTALS = ("income", "cash_flow")
_DAY = pd.Timedelta(days=1)
_gate, _last = threading.Lock(), [0.0]


def load_accounts(tickers: list[str], cache_dir: Path, max_age_days: float = 7,
                  max_workers: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(filings, prices) for the tickers; stale ones are refetched, failures keep old rows.

    `prices` holds month-end closes without dividend adjustment.
    """
    paths = [Path(cache_dir) / f"accounts_{n}.parquet" for n in ("filings", "prices")]
    old = [pd.read_parquet(p) if p.exists() else pd.DataFrame() for p in paths]
    fresh: set[str] = set()
    if len(old[1]):
        age = time.time() - old[1].groupby("ticker")["fetched_at"].max()
        fresh = set(age[age < max_age_days * 86400].index)
    wanted = [t for t in tickers if t not in fresh]
    if wanted:
        try:
            listed = _get("https://www.sec.gov/files/company_tickers.json").values()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Company accounts unavailable: %s", exc)
            listed = []
        ids = {row["ticker"]: row["cik_str"] for row in listed}
        with ThreadPoolExecutor(max_workers) as pool:
            got = [r for r in pool.map(lambda t: _fetch(t, ids.get(t)), wanted) if r]
        if len(got) < len(wanted):
            logger.warning("Company accounts: %d of %d tickers unavailable",
                           len(wanted) - len(got), len(wanted))
        if got:
            done = {r[1]["ticker"].iloc[0] for r in got}
            for i, path in enumerate(paths):
                kept = old[i][~old[i]["ticker"].isin(done)] if len(old[i]) else old[i]
                old[i] = pd.concat([f for f in (kept, *(r[i] for r in got)) if len(f)],
                                   ignore_index=True)
                path.parent.mkdir(parents=True, exist_ok=True)
                old[i].to_parquet(path)
    return tuple(f[f["ticker"].isin(tickers)].reset_index(drop=True) if len(f) else f for f in old)


def _get(url: str) -> dict:
    with _gate:
        time.sleep(max(0.0, _last[0] + _PAUSE - time.monotonic()))
        _last[0] = time.monotonic()
    response = httpx.get(url, headers=sec_headers(), timeout=60)
    response.raise_for_status()
    return response.json()


def _fetch(ticker: str, cik: int | None) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    if cik is None:
        return None
    try:
        facts = _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")["facts"]
        quote = yf.Ticker(ticker)
        raw = quote.history(period="max", auto_adjust=False)
        filings = parse_filings(facts)
        if filings.empty or raw.empty:
            return None
        value = quote.fast_info["marketCap"]
    except Exception as exc:
        logger.debug("Accounts fetch failed for %s: %s", ticker, exc)
        return None
    raw.index = raw.index.tz_localize(None).normalize()
    filings["shares"] = split_adjusted(filings, raw["Stock Splits"], raw["Close"].iloc[-1], value)
    close = raw["Close"]
    month_end = close[~close.index.to_period("M").duplicated(keep="last")]
    prices = pd.DataFrame({"ticker": ticker, "date": month_end.index,
                           "price": month_end.to_numpy(), "fetched_at": time.time()})
    return filings.assign(ticker=ticker), prices


def split_adjusted(filings: pd.DataFrame, splits: pd.Series, price: float,
                   market_value: float | None) -> pd.Series:
    """Share counts in today's split basis, scaled where they count another share class."""
    splits = splits[splits > 0]
    factor = [splits[splits.index > day].prod() for day in filings["filed"]]
    shares = filings["shares"] * factor
    typical = shares.median()
    shares = shares.where((shares > typical / 20) & (shares < typical * 20))   # unit mistakes
    known = shares.dropna()
    if market_value and len(known):
        scale = market_value / (known.iloc[-1] * price)
        if not 0.5 < scale < 2:
            shares = shares * scale
    return shares


def parse_filings(facts: dict) -> pd.DataFrame:
    """One row per annual or quarterly report, oldest first."""
    gaap = facts.get("us-gaap", {})
    columns = {}
    for name, concepts in _FACTS.items():
        unit = "shares" if name == "shares" else "USD"
        found: dict[str, tuple] = {}
        for concept in concepts:
            rows = pd.DataFrame(gaap.get(concept, {}).get("units", {}).get(unit, []))
            if rows.empty:
                continue
            rows = rows[rows["form"].isin(["10-K", "10-Q"])].copy()
            for c in ("start", "end", "filed"):
                rows[c] = pd.to_datetime(rows[c]) if c in rows else pd.NaT
            values = _yearly_totals(rows) if name in _TOTALS else {
                accn: r.sort_values("end")["val"].iloc[-1] for accn, r in rows.groupby("accn")}
            filed = rows.groupby("accn")["filed"].first()
            for accn, value in values.items():
                found.setdefault(accn, (filed[accn], value))
        columns[name] = pd.Series({a: v for a, (_, v) in found.items()}, dtype=float)
        columns[f"filed_{name}"] = pd.Series({a: d for a, (d, _) in found.items()},
                                             dtype="datetime64[ns]")
    table = pd.DataFrame(columns)
    table["filed"] = table[[c for c in table if c.startswith("filed_")]].min(axis=1)
    table = table[["filed", *_FACTS]].dropna(subset=["filed"]).sort_values("filed")
    return table.ffill().reset_index(drop=True)


def _yearly_totals(rows: pd.DataFrame) -> dict[str, float]:
    """Trailing 12-month total per filing: last year + this year to date - same part last year."""
    rows = rows.assign(days=(rows["end"] - rows["start"]).dt.days).dropna(subset=["days"])
    out: dict[str, float] = {}
    years: dict[pd.Timestamp, float] = {}      # year end -> annual total, as known so far
    order = rows.groupby("accn")["filed"].first().sort_values(kind="stable")
    groups = dict(tuple(rows.groupby("accn")))
    for accn in order.index:
        r = groups[accn]
        annual = r[r["days"].between(350, 380)]
        years.update(zip(annual["end"], annual["val"]))
        latest = r[r["end"] == r["end"].max()].sort_values("days").iloc[-1]
        if latest["days"] >= 350:
            out[accn] = float(latest["val"])
            continue
        before = r[((latest["end"] - r["end"]).dt.days.between(350, 380))
                   & ((r["days"] - latest["days"]).abs() < 12)]
        last_year = next((v for end, v in years.items()
                          if abs((latest["start"] - _DAY - end).days) < 8), np.nan)
        if len(before) and np.isfinite(last_year):
            out[accn] = float(last_year + latest["val"] - before["val"].iloc[-1])
    return out
