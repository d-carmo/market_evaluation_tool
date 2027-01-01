#!/usr/bin/env python3
"""Update the Top picks tab: rank stocks, store the picks, score past ones.

The API runs this daily. To run it by hand:  python suggestions.py [--retrain]
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from config import AppConfig, load_config
from data import fetch_all
from data.cache import DataCache
from data.earnings import load_earnings
from data.exceptions import MLError
from features import build_features_all
from prediction.pooled import add_forward_returns
from prediction.ranking import (
    BLOCKS, MIN_STOCKS, N_PICKS, RankingModel, build_ranking_panel, holding_returns, in_block,
    typical_move,
)
from prediction.reasons import explain
from storage.orm_models import SuggestionORM
from storage.repository import SuggestionRepository, TickerRepository

logger = logging.getLogger(__name__)

UNIVERSE_FILE = Path(__file__).parent / "universe.csv"
INDEX_FUND = "SPY"     # what the picks are measured against
_RECENT_BARS = 500     # enough for every indicator when no training is due


def load_universe(path: Path = UNIVERSE_FILE) -> dict[str, pd.Timestamp]:
    """S&P 500 members and the day each one joined."""
    if not path.exists():
        return {}
    rows = pd.read_csv(path, parse_dates=["added"])
    return dict(zip(rows["ticker"], rows["added"]))


def load_companies(path: Path = UNIVERSE_FILE) -> dict[str, dict[str, str]]:
    """Name and current sector of each S&P 500 member."""
    if not path.exists():
        return {}
    return pd.read_csv(path).set_index("ticker")[["name", "sector"]].to_dict("index")


def update_suggestions(db: Session, config: AppConfig, retrain: bool = False) -> int:
    """Rank the market for every horizon and store the result. Returns rows stored."""
    watchlist = {t for t, m in TickerRepository(db).get_all_active().items() if m == "stock"}
    members = load_universe()
    sectors = {t: c["sector"] for t, c in load_companies().items()}
    symbols = sorted(watchlist | set(members))
    cache = DataCache(Path(".cache"), config.cache_ttl_hours)
    market = fetch_all(dict.fromkeys(symbols, "stock"), config.suggestion_history_days,
                       cache, config.max_fetch_workers)
    if len(market) < MIN_STOCKS:
        raise MLError(f"suggestions need at least {MIN_STOCKS} stocks, got {len(market)}")

    fund = fetch_all({INDEX_FUND: "stock"}, config.suggestion_history_days, cache, 1).get(INDEX_FUND)
    if fund is None:
        raise MLError(f"suggestions need prices of {INDEX_FUND} to compare with")

    models = {h: RankingModel(Path(config.model_dir), h) for h in config.horizons}
    due = [h for h, m in models.items() if retrain or m.age_days() >= config.suggestion_retrain_days]
    full = market
    if not due:
        market = {t: replace(d, df=d.df.tail(_RECENT_BARS)) for t, d in market.items()}
    enriched = build_features_all(market, max_workers=config.max_compute_workers)
    earnings = load_earnings(sorted(enriched), Path(".cache"))
    panel = build_ranking_panel(enriched, earnings, members)
    for h in due:
        report = models[h].train_and_save(panel, sectors, fund.df)
        logger.info("Ranking model h=%dd: picks beat the index fund by %.2f%% (%.2f%% to %.2f%%)",
                    h, report.edge * 100, report.edge_low * 100, report.edge_high * 100)

    latest = _latest_rows(panel)
    rows = [row for h, m in models.items() for row in _suggest(latest, m, watchlist, sectors)]
    repo = SuggestionRepository(db)
    repo.replace_for_bar(latest["date"].iloc[0].to_pydatetime(), rows)
    score_past(repo, {t: d.df for t, d in full.items()}, fund.df)
    return len(rows)


def _latest_rows(panel: pd.DataFrame) -> pd.DataFrame:
    """All stocks on the most recent date that most of them have a price for."""
    counts = panel.groupby("date").size()
    day = counts[counts >= counts.tail(20).max() / 2].index.max()
    return panel[panel["date"] == day].reset_index(drop=True)


def _suggest(rows: pd.DataFrame, model: RankingModel, watchlist: set[str],
             sectors: dict[str, str]) -> list[SuggestionORM]:
    """Rows for the top picks, the trade blocks and every watchlist stock, best first.

    Only index members are ranked and can be picks, as in the test. A watchlist stock
    outside the index gets the rank it would have had among them.
    """
    rows = rows.assign(score=model.score(rows)).sort_values("score", ascending=False)
    n_members = int(rows["member"].sum())
    swing = typical_move(rows["vol"], model.horizon)
    ranked = rows[rows["member"]].assign(sector=lambda r: r["ticker"].map(sectors))
    blocks = {name: set(ranked.loc[in_block(ranked, b), "ticker"]) for name, b in BLOCKS.items()}
    reasons = explain(rows, model.effects(rows))
    out = []
    better = 0
    for row, move, why in zip(rows.itertuples(), swing, reasons):
        rank = better + 1
        better += row.member
        is_pick = bool(row.member and rank <= N_PICKS)
        mine = [name for name, tickers in blocks.items() if row.ticker in tickers]
        if not (is_pick or mine or row.ticker in watchlist):
            continue
        out.append(SuggestionORM(
            generated_at=datetime.now(timezone.utc).replace(tzinfo=None),
            bar_at=row.date.to_pydatetime(), horizon_days=model.horizon, ticker=row.ticker,
            rank=rank, n_ranked=n_members, is_pick=is_pick,
            blocks=",".join(mine) or None,
            in_watchlist=row.ticker in watchlist, price=float(row.close),
            typical_move=_number(move), momentum_6m=_number(row.mom_120),
            earnings_surprise=_number(row.earn_surprise), earnings_in_days=_number(row.earn_next),
            reasons=json.dumps(why),
        ))
    return out


def _number(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def score_past(repo: SuggestionRepository, history: dict[str, pd.DataFrame],
               fund: pd.DataFrame) -> int:
    """Fill in what buying at the next open earned, for each suggestion, the average stock and the index fund."""
    pending = repo.unscored()
    if not pending:
        return 0
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    frames = []
    for ticker, df in history.items():
        dates = df.index.tz_convert(None).normalize()
        finished = dates < today           # today's price can still move
        frames.append(pd.DataFrame({"ticker": ticker, "date": dates[finished],
                                    "close": df["close"].to_numpy()[finished],
                                    "next_open": df["open"].shift(-1).to_numpy()[finished]}))
    prices = pd.concat(frames, ignore_index=True)
    done = 0
    for horizon in {s.horizon_days for s in pending}:
        prices["ret"] = ((1 + add_forward_returns(prices, horizon))
                         * prices["close"] / prices["next_open"] - 1)
        known = prices.dropna(subset=["ret"])
        outcome = known.set_index(["date", "ticker"])["ret"]
        average = known.groupby("date")["ret"].mean()
        index = holding_returns(fund, horizon)
        for s in pending:
            key = (pd.Timestamp(s.bar_at), s.ticker)
            if s.horizon_days == horizon and key in outcome.index and pd.notna(index.get(key[0])):
                s.actual_return = float(outcome[key])
                s.average_return = float(average[key[0]])
                s.index_return = float(index[key[0]])
                done += 1
    repo.commit()
    return done


def main() -> None:
    from storage.session import get_session, init_db
    parser = argparse.ArgumentParser(description="Update stock suggestions")
    parser.add_argument("--retrain", action="store_true", help="retrain and retest the models now")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    config = load_config()
    init_db(config.db_url)
    db = next(get_session())
    try:
        print(f"Stored {update_suggestions(db, config, args.retrain)} suggestions")
    finally:
        db.close()


if __name__ == "__main__":
    main()
