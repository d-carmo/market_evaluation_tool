"""Features for the shared model: comparable across tickers and market-aware.

A *panel* is a long DataFrame with one row per (ticker, date). Market columns are
derived from other tickers, so live predictions for a single ticker need the recent
rows of the rest; those are kept in a small *context* frame (see `recent_context`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.models import EnrichedData
from prediction.labels import bar_dates
from prediction.trainer import SENTIMENT_FEATURES, TRAINING_FEATURES, _add_derived

# Excluded: raw MACD (scales with price) and sentiment (no history to learn from).
_INDICATORS = [
    c for c in TRAINING_FEATURES
    if c not in ("macd_hist", "returns_1d", "returns_5d",
                 *SENTIMENT_FEATURES)
]
_TICKER_FEATURES = [
    "r1", "r5", "r20", "n1", "n5", "n20", "n60", "vol", "vol_ratio", "dist_200",
    "is_crypto", "is_commodity",
]
_MARKET_SOURCE = ["r1", "r5", "r20", "vol"]
_MARKET_FEATURES = [f"mkt_{c}" for c in _MARKET_SOURCE] + ["rel_r5", "rel_r20", "rank_r5", "rank_r20"]
POOLED_FEATURES: list[str] = _INDICATORS + _TICKER_FEATURES + _MARKET_FEATURES

# Crypto model only. Tested 2017-2026: price features alone did not help; the gain at
# 30 days comes from the halving clock, which rests on about three cycles.
BITCOIN_FEATURES = [
    "btc_r1", "btc_r3", "btc_low7", "btc_high7", "btc_r5", "btc_r20", "btc_r90",
    "btc_vol", "btc_dist_200", "btc_drawdown", "btc_halving_days",
]
GROUP_FEATURES: dict[str, list[str]] = {
    "stock": POOLED_FEATURES,                       # stocks and commodities
    "crypto": POOLED_FEATURES + BITCOIN_FEATURES,
}
_BITCOIN = "BTC-USD"
_HALVINGS = pd.to_datetime(["2012-11-28", "2016-07-09", "2020-05-11", "2024-04-20"])  # add 2028

_WARMUP_BARS = 60
_MIN_MARKET_TICKERS = 5
_MAX_STALE = pd.Timedelta(days=5)
_CONTEXT_COLS = ["ticker", "date", "is_crypto", *_MARKET_SOURCE, *BITCOIN_FEATURES]


def ticker_rows(data: EnrichedData) -> pd.DataFrame:
    """Per-ticker features (no market columns) with `ticker`, `date` and `close`."""
    df = _add_derived(data.df[data.df["close"] > 0])
    close, daily = df["close"], df["close"].pct_change(1)
    vol = daily.rolling(20).std()

    out = df.reindex(columns=_INDICATORS).copy()
    for n in (1, 5, 20, 60):
        change = close.pct_change(n)
        out[f"n{n}"] = change / (vol * np.sqrt(n))
        if n != 60:
            out[f"r{n}"] = change
    out["vol"] = vol
    out["vol_ratio"] = vol / daily.rolling(60).std()
    out["dist_200"] = (close / close.rolling(200).mean() - 1) / vol
    out["is_crypto"] = float(data.market_type == "crypto")
    out["is_commodity"] = float(data.market_type == "commodity")

    out = out.replace([np.inf, -np.inf], np.nan).astype(float)
    out["close"] = close
    out["ticker"] = data.ticker
    out["date"] = bar_dates(df.index)
    return out.reset_index(drop=True)


def asset_group(market_type: str) -> str:
    """Which shared model a market type belongs to."""
    return "crypto" if market_type == "crypto" else "stock"


def bitcoin_features(data: EnrichedData) -> pd.DataFrame:
    """Bitcoin trend, shocks and halving clock by date. `data` must be Bitcoin's."""
    close = data.df["close"][data.df["close"] > 0]
    dates, daily = bar_dates(close.index), close.pct_change(1)
    since = np.searchsorted(_HALVINGS.values, dates.values, side="right") - 1
    out = pd.DataFrame({
        "date": dates,
        **{f"btc_r{n}": close.pct_change(n).to_numpy() for n in (1, 3, 5, 20, 90)},
        "btc_low7": daily.rolling(7).min().to_numpy(),
        "btc_high7": daily.rolling(7).max().to_numpy(),
        "btc_vol": daily.rolling(20).std().to_numpy(),
        "btc_dist_200": (close / close.rolling(200).mean() - 1).to_numpy(),
        "btc_drawdown": (close / close.cummax() - 1).to_numpy(),
        "btc_halving_days": (dates - _HALVINGS[since]).days.astype(float),
    })
    return out.drop_duplicates("date", keep="last")


def _add_bitcoin(rows: pd.DataFrame, bitcoin: pd.DataFrame | None) -> pd.DataFrame:
    """Attach Bitcoin columns as of each row's date; they stay empty for non-crypto."""
    if bitcoin is None or bitcoin.empty:
        return rows.assign(**{c: np.nan for c in BITCOIN_FEATURES})
    bitcoin = bitcoin[["date", *BITCOIN_FEATURES]].sort_values("date")
    bitcoin = bitcoin.assign(date=bitcoin["date"].astype(rows["date"].dtype))
    out = pd.merge_asof(rows, bitcoin, on="date", tolerance=_MAX_STALE)
    out.loc[out["is_crypto"] == 0, BITCOIN_FEATURES] = np.nan
    return out


def build_panel(enriched: dict[str, EnrichedData]) -> pd.DataFrame:
    """Full training panel for all tickers, market columns included."""
    frames = [ticker_rows(d).iloc[_WARMUP_BARS:] for d in enriched.values()]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=["ticker", "date", "close", *GROUP_FEATURES["crypto"]])
    panel = pd.concat(frames, ignore_index=True).sort_values(["date", "ticker"], ignore_index=True)
    bitcoin = bitcoin_features(enriched[_BITCOIN]) if _BITCOIN in enriched else None
    return _add_bitcoin(_add_ranks(_add_market(panel, panel)), bitcoin)


def recent_context(panel: pd.DataFrame) -> pd.DataFrame:
    """The last few weeks of the columns other tickers' market features depend on."""
    recent = panel["date"] >= panel["date"].max() - pd.Timedelta(days=21)
    return panel.loc[recent, _CONTEXT_COLS].reset_index(drop=True)


def latest_features(data: EnrichedData, context: pd.DataFrame) -> np.ndarray | None:
    """Feature row for the most recent bar, or None if the context is too old."""
    rows = ticker_rows(data)
    if rows.empty:
        return None
    row = rows.iloc[-1:]
    day = row["date"].iloc[0]

    peers = context[(context["ticker"] != data.ticker)
                    & (context["date"] <= day) & (context["date"] >= day - _MAX_STALE)]
    if peers.empty:
        return None

    everyone = pd.concat([peers, row], ignore_index=True)
    row = _add_market(row, everyone)
    # Rank against each peer's latest bar, which may be a day or two older.
    latest = peers.sort_values("date").groupby("ticker").tail(1).assign(date=day)
    ranked = _add_ranks(pd.concat([latest, row], ignore_index=True))
    row = ranked.iloc[-1:].drop(columns=BITCOIN_FEATURES, errors="ignore")
    if data.ticker == _BITCOIN:
        bitcoin = bitcoin_features(data)
    else:
        bitcoin = context[(context["ticker"] == _BITCOIN) & (context["date"] <= day)]
    row = _add_bitcoin(row, bitcoin)
    return row[GROUP_FEATURES[asset_group(data.market_type)]].to_numpy(dtype=float)


def _add_market(rows: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    """Attach averages over non-crypto tickers as of each row's date."""
    grouped = source[source["is_crypto"] == 0].groupby("date")[_MARKET_SOURCE]
    market = grouped.mean()[grouped.size() >= _MIN_MARKET_TICKERS].add_prefix("mkt_")
    market.index = market.index.astype(rows["date"].dtype)
    out = pd.merge_asof(rows, market.reset_index(), on="date", tolerance=_MAX_STALE)
    for col in ("r5", "r20"):
        out[f"rel_{col}"] = out[col] - out[f"mkt_{col}"]
    return out


def _add_ranks(panel: pd.DataFrame) -> pd.DataFrame:
    """Attach percentile ranks among same-day crypto or non-crypto tickers."""
    groups = panel.groupby(["date", "is_crypto"])
    return panel.assign(**{f"rank_{c}": groups[c].rank(pct=True) for c in ("r5", "r20")})
