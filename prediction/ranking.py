"""Rank stocks by their expected return relative to risk, against each other.

Predicting whether a stock beats the others works slightly better than predicting
up or down, and only across a wide market: see ACCURACY_PLAN.md. Every saved model
carries a walk-forward report of what its top picks actually earned.

Training and testing only use a stock from the day it joined the index. Using today's
members for the past roughly doubles the apparent edge, because companies join after
they have done well.

The verdict compares picks with an S&P 500 index fund over the same days, because that is what the
money would otherwise buy. Companies that crashed out of the index are missing here, which flatters
volatile stocks most, so picks must also beat equally volatile stocks before they count as proven.

Scores are the average of several models that differ only in their random seed, and results
cover every possible day to start. One model on every fifth day gave a lead that was partly
luck, and two such models shared only about three quarters of their picks.

Results assume buying at the open after the ranking's prices, because nobody can buy at
the close a ranking is computed from. That assumption alone flattered the 7-day edge.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from data.exceptions import MLError
from data.models import EnrichedData
from prediction.labels import bar_dates
from prediction.pooled import add_forward_returns
from prediction.pooled_features import POOLED_FEATURES, build_panel
from prediction.trainer import _get_lock, _sha256
from prediction.validation import purge_gap

logger = logging.getLogger(__name__)

MOMENTUM_FEATURES = ["mom_120", "mom_250", "from_high", "rank_mom_120", "rank_mom_250", "rank_vol"]
EARNINGS_FEATURES = ["earn_since", "earn_next", "earn_surprise", "earn_surprise_4", "earn_reaction"]
RANKING_FEATURES = POOLED_FEATURES + MOMENTUM_FEATURES + EARNINGS_FEATURES

N_PICKS = 20               # best-ranked index members that count as picks
TRADING_COST = 0.001       # assumed cost of buying and selling once
MIN_STOCKS = 60            # fewest stocks worth ranking against each other
_METHOD = "against the index fund, with top picks per day, risk sized, 5 seeds, every start day"   # how results were computed; other saved results are redone
_TRADING_DAYS = 252 / 365
_EARNINGS_NOTICE_DAYS = 14  # report dates are public about two weeks ahead
_MIN_TRAIN_DATES = 500
_TEST_YEARS = 10
_SEEDS = (1, 2, 3, 4, 5)
_CHAIN_STEP = 5             # periods this many trading days apart form one `start` group
_PARAMS = dict(
    max_depth=3, learning_rate=0.03, subsample=0.6, colsample_bytree=0.5,
    min_child_weight=50, reg_lambda=20, tree_method="hist", verbosity=0,
    nthread=max(1, (os.cpu_count() or 2) // 2),
)
_TREES = 300


@dataclass(frozen=True)
class Block:
    """A set of stocks to buy together, less of those that move more (see `risk_weights`)."""

    size: int
    per_sector: int | None = None     # most stocks from one sector


BLOCKS = {"focused": Block(10), "spread": Block(15, per_sector=3)}


@dataclass(frozen=True)
class RankingReport:
    """Walk-forward results of the top picks. Returns are fractions per holding period."""

    horizon: int
    trained_at: str
    data_until: str
    test_from: str
    n_dates: int
    n_stocks: int
    picks_return: float
    index_return: float       # the index fund, same days
    edge: float               # picks minus the index fund
    edge_low: float           # 95% range of the edge
    edge_high: float
    fair_edge: float          # picks minus equally volatile stocks
    fair_low: float
    fair_high: float
    picks_up: float           # share of picks that gained
    average_up: float         # the same for every ranked stock
    bad_period: float         # picks' return in the worst 1 of 20 periods
    years_ahead: int
    years: int

    @property
    def verdict(self) -> str:
        """How far the lead over the index fund can be trusted after trading costs."""
        if self.edge_low > TRADING_COST and self.fair_edge > TRADING_COST:
            return "proven"
        return "weak" if self.edge > TRADING_COST else "none"


@dataclass(frozen=True)
class BlockReport(RankingReport):
    """Walk-forward results of buying one block, plus what is needed for an outlook."""

    chance_profit: float          # share of periods with a gain after costs
    chance_profit_index: float    # share of periods in which the index fund gained
    chance_beat: float            # share of periods ahead of the index fund after costs
    low_moves: float              # worst 1 in 10 outcome, in typical moves from the mean
    high_moves: float             # best 1 in 10

    def outlook(self, move: float) -> tuple[float, float, float]:
        """Low, average and high result after costs, given the block's current typical move.

        The range follows current volatility: a fixed one missed far too often in jumpy
        markets. Four of five tested outcomes fell inside it.
        """
        mean = self.picks_return - TRADING_COST
        return mean + self.low_moves * move, mean, mean + self.high_moves * move


def typical_move(vol, horizon: int):
    """One standard deviation over `horizon` calendar days, from daily volatility."""
    return vol * np.sqrt(max(1.0, horizon * _TRADING_DAYS))


def in_block(ranked: pd.DataFrame, block: Block) -> pd.Series:
    """Which rows belong to the block on each date. Rows must be sorted best first."""
    allowed = pd.Series(True, index=ranked.index)
    if block.per_sector:
        # A stock with no known sector counts as its own
        sector = ranked["sector"].fillna(ranked["ticker"])
        allowed = ranked.groupby(["date", sector]).cumcount() < block.per_sector
    return allowed & (allowed.groupby(ranked["date"]).cumsum() <= block.size)


def risk_weights(vol: pd.Series, dates: pd.Series) -> pd.Series:
    """Share of the money per stock on each date, so that each carries similar risk.

    A stock that moves twice as much gets half the money. Unknown volatility counts as typical.
    """
    calm = 1 / vol.where(vol > 0)
    calm = calm.fillna(calm.groupby(dates).transform("median")).fillna(1.0)
    return calm / calm.groupby(dates).transform("sum")


def holding_returns(prices: pd.DataFrame, horizon: int) -> pd.Series:
    """What one fund earned per date, bought at the next open like the picks."""
    dates = pd.DatetimeIndex(prices.index).tz_localize(None).normalize()
    rows = pd.DataFrame({"ticker": "", "date": dates, "close": prices["close"].to_numpy(),
                         "next_open": prices["open"].shift(-1).to_numpy()})
    earned = (1 + add_forward_returns(rows, horizon)) * rows["close"] / rows["next_open"] - 1
    return pd.Series(earned.to_numpy(), index=dates)


def _peer_returns(scored: pd.DataFrame) -> pd.Series:
    """Average return of the tenth of stocks that is as volatile, on the same date."""
    tenth = (scored.groupby("date")["vol"].rank(pct=True) * 10).clip(upper=9.99) // 1
    return scored.groupby(["date", tenth.fillna(-1)])["ret"].transform("mean")


def _block_mean(rows: pd.DataFrame, column: str) -> pd.Series:
    """Average of a column per date, weighted by the money in each stock."""
    return (rows[column] * risk_weights(rows["vol"], rows["date"])).groupby(rows["date"]).sum()


# ── Features ──────────────────────────────────────────────────────────────────

def build_ranking_panel(
    enriched: dict[str, EnrichedData], earnings: pd.DataFrame, members: dict[str, pd.Timestamp]
) -> pd.DataFrame:
    """Shared-model features plus long-term momentum and earnings, stocks only.

    `members` maps each index member to the day it joined; `member` is True from then on.
    """
    panel = build_panel({t: d for t, d in enriched.items() if d.market_type == "stock"})
    if panel.empty:
        return panel.reindex(columns=["ticker", "date", "close", "next_open", "date_no", "member", *RANKING_FEATURES])
    panel = panel.sort_values(["ticker", "date"], ignore_index=True)
    panel["next_open"] = _next_open(panel, enriched)
    close = panel.groupby("ticker")["close"]
    high = close.transform(lambda s: s.rolling(250, min_periods=120).max())
    panel["mom_120"] = close.pct_change(120)
    panel["mom_250"] = close.shift(20) / close.shift(250) - 1
    panel["from_high"] = panel["close"] / high - 1
    by_date = panel.groupby("date")
    panel["rank_mom_120"] = by_date["mom_120"].rank(pct=True)
    panel["rank_mom_250"] = by_date["mom_250"].rank(pct=True)
    panel["rank_vol"] = by_date["vol"].rank(pct=True)

    market = (1 + by_date["r1"].median().fillna(0)).cumprod()
    reports = dict(tuple(earnings.groupby("ticker"))) if len(earnings) else {}
    parts = [_earnings_columns(rows, reports.get(t), market) for t, rows in panel.groupby("ticker")]
    panel = panel.join(pd.concat(parts))
    panel["date_no"] = panel["date"].rank(method="dense").astype(int)
    joined = pd.to_datetime(panel["ticker"].map(members))
    panel["member"] = joined.notna() & (joined <= panel["date"])
    return panel.astype(dict.fromkeys(RANKING_FEATURES, "float32"))   # half the memory


def _next_open(panel: pd.DataFrame, enriched: dict[str, EnrichedData]) -> pd.Series:
    """The first price a stock could be bought at after each row's close."""
    out = pd.Series(np.nan, index=panel.index)
    for ticker, rows in panel.groupby("ticker"):
        df = enriched[ticker].df
        opens = pd.Series(df["open"].to_numpy(), index=bar_dates(df.index)).shift(-1)
        out[rows.index] = opens.where(opens > 0).reindex(rows["date"]).to_numpy()
    return out


def _earnings_columns(rows: pd.DataFrame, reports: pd.DataFrame | None,
                      market: pd.Series) -> pd.DataFrame:
    """Earnings features for one ticker, using only what was public on each date."""
    out = pd.DataFrame(np.nan, index=rows.index, columns=EARNINGS_FEATURES)
    if reports is None or reports.empty:
        return out
    reports = reports.sort_values("day")
    one_day = np.timedelta64(1, "D")
    dates = rows["date"].to_numpy().astype("datetime64[ns]")
    day = reports["day"].to_numpy().astype("datetime64[ns]")
    known = reports["available"].to_numpy().astype("datetime64[ns]")

    upcoming = np.searchsorted(day, dates, side="right")
    has_next = upcoming < len(day)
    wait = np.full(len(rows), np.nan)
    wait[has_next] = (day[upcoming[has_next]] - dates[has_next]) / one_day
    out["earn_next"] = np.where(wait <= _EARNINGS_NOTICE_DAYS, wait, np.nan)

    # Price reaction: last close before the report to first close after it, vs the market.
    before = np.searchsorted(dates, day, side="left") - 1
    after = np.searchsorted(dates, known, side="left")
    seen = (before >= 0) & (after < len(rows))
    close, level = rows["close"].to_numpy(), market.reindex(rows["date"]).to_numpy()
    reaction = np.full(len(day), np.nan)
    b, a = before[seen], after[seen]
    reaction[seen] = close[a] / close[b] - level[a] / level[b]

    last = np.searchsorted(known, dates, side="right") - 1
    past = last >= 0
    last = last[past]
    surprise = reports["surprise"]
    out.loc[past, "earn_since"] = np.minimum((dates[past] - known[last]) / one_day, 120)
    out.loc[past, "earn_surprise"] = surprise.to_numpy()[last]
    out.loc[past, "earn_surprise_4"] = surprise.rolling(4, min_periods=2).mean().to_numpy()[last]
    out.loc[past, "earn_reaction"] = reaction[last]
    return out


# ── Model ─────────────────────────────────────────────────────────────────────

def _targets(panel: pd.DataFrame, returns: pd.Series) -> pd.Series:
    """Daily percentile rank of each member's risk-adjusted return versus the median."""
    returns = returns.where(panel["member"])
    excess = returns - returns.groupby(panel["date"]).transform("median")
    return (excess / panel["vol"]).groupby(panel["date"]).rank(pct=True)


class _Ensemble:
    """Models that differ only in their seed; predicts their average."""

    def __init__(self, boosters: list) -> None:
        self._boosters = boosters

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.mean([b.inplace_predict(features) for b in self._boosters], axis=0)

    def effects(self, features: pd.DataFrame) -> pd.DataFrame:
        """How much each input moved each row's score; the last one, the base, is left out."""
        import xgboost as xgb
        data = xgb.DMatrix(features)
        parts = np.mean([b.predict(data, pred_contribs=True) for b in self._boosters], axis=0)
        return pd.DataFrame(parts[:, :-1], index=features.index, columns=features.columns)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps([json.loads(b.save_raw("json")) for b in self._boosters]))

    @classmethod
    def load(cls, path: Path) -> _Ensemble:
        import xgboost as xgb
        return cls([xgb.Booster(model_file=bytearray(json.dumps(saved).encode()))
                    for saved in json.loads(path.read_text())])


def _fit(panel: pd.DataFrame, target: pd.Series, rows: pd.Series) -> _Ensemble:
    import xgboost as xgb
    # Neighbouring days are near-duplicates, so every third one is enough.
    rows = rows & target.notna() & (panel["date_no"] % 3 == 0)
    data = xgb.QuantileDMatrix(panel.loc[rows, RANKING_FEATURES], target[rows],
                               nthread=_PARAMS["nthread"])
    return _Ensemble([xgb.train({**_PARAMS, "seed": seed}, data, _TREES) for seed in _SEEDS])


def walk_forward(panel: pd.DataFrame, returns: pd.Series, horizon: int) -> pd.DataFrame:
    """Out-of-sample scores: each year is ranked by a model trained only on the past.

    `ret` is what buying at the next open earned.
    """
    earned = (1 + returns) * panel["close"] / panel["next_open"] - 1
    target = _targets(panel, returns)
    dates = np.sort(panel["date"].unique())
    if len(dates) <= _MIN_TRAIN_DATES:
        raise MLError("ranking model: not enough history to test")
    first = max(pd.Timestamp(dates[_MIN_TRAIN_DATES]).year + 1,
                pd.Timestamp(dates[-1]).year - _TEST_YEARS + 1)
    parts = []
    for year in range(first, pd.Timestamp(dates[-1]).year + 1):
        start = pd.Timestamp(year, 1, 1)
        test = panel["date"].dt.year.eq(year) & earned.notna() & panel["member"]
        if not test.any():
            continue
        model = _fit(panel, target, panel["date"] < start - purge_gap(horizon))
        part = panel.loc[test, ["date", "date_no", "ticker", "vol"]].copy()
        part["score"] = model.predict(panel.loc[test, RANKING_FEATURES])
        part["ret"] = earned[test]
        parts.append(part)
    if not parts:
        raise MLError("ranking model: not enough history to test")
    return pd.concat(parts, ignore_index=True)


def summarise(scored: pd.DataFrame, horizon: int, data_until: str,
              block: Block | None = None) -> RankingReport:
    """What the top picks, or a block, earned compared with the index fund (column `index`)."""
    by_date = scored.groupby("date")
    size = by_date["score"].transform("size")
    scored = scored[size >= MIN_STOCKS]
    if scored.empty:
        raise MLError(f"ranking model needs at least {MIN_STOCKS} stocks")
    scored = scored.assign(peers=_peer_returns(scored))
    scored = scored.sort_values(["date", "score"], ascending=[True, False], kind="stable")
    by_date = scored.groupby("date")
    top = scored[in_block(scored, block or Block(N_PICKS))]
    picks = _block_mean(top, "ret") if block else top.groupby("date")["ret"].mean()
    peers = _block_mean(top, "peers") if block else top.groupby("date")["peers"].mean()
    index = by_date["index"].first()
    edge, fair = picks - index, picks - peers
    low, high = _block_range(edge)
    fair_low, fair_high = _block_range(fair)
    yearly = edge.groupby(edge.index.year).mean()
    result = dict(
        horizon=horizon,
        trained_at=datetime.now(timezone.utc).isoformat(),
        data_until=data_until,
        test_from=str(edge.index.min().date()),
        n_dates=len(edge),
        n_stocks=int(scored["ticker"].nunique()),
        picks_return=float(picks.mean()),
        index_return=float(index.mean()),
        edge=float(edge.mean()),
        edge_low=low,
        edge_high=high,
        fair_edge=float(fair.mean()),
        fair_low=fair_low,
        fair_high=fair_high,
        picks_up=float((top["ret"] > 0).mean()),
        average_up=float((scored["ret"] > 0).mean()),
        bad_period=float(picks.quantile(0.05)),
        years_ahead=int((yearly > 0).sum()),
        years=len(yearly),
    )
    if block is None:
        return RankingReport(**result)
    moves = (picks - picks.mean()) / typical_move(_block_mean(top, "vol"), horizon)
    return BlockReport(
        **result,
        chance_profit=float((picks > TRADING_COST).mean()),
        chance_profit_index=float((index > 0).mean()),
        chance_beat=float((edge > TRADING_COST).mean()),
        low_moves=float(moves.quantile(0.1)),
        high_moves=float(moves.quantile(0.9)),
    )


def period_results(scored: pd.DataFrame) -> pd.DataFrame:
    """Return of every block, the top picks, the average stock and the index fund for every start day.

    Periods with the same `start` (0 to 4) are a trading week apart.
    """
    scored = scored.sort_values(["date", "score"], ascending=[True, False], kind="stable")
    columns = {name: _block_mean(scored[in_block(scored, b)], "ret")
               for name, b in BLOCKS.items()}
    by_date = scored.groupby("date")
    picks = scored[in_block(scored, Block(N_PICKS))].groupby("date")["ret"].mean()
    return pd.DataFrame({**columns, "picks": picks, "average": by_date["ret"].mean(),
                         "index": by_date["index"].first(),
                         "start": by_date["date_no"].first() % _CHAIN_STEP})


def _block_range(values: pd.Series, block_days: int = 60) -> tuple[float, float]:
    """95% range of the mean, resampling 60-day blocks because periods overlap."""
    blocks = (values.index - values.index.min()).days // block_days
    totals = values.groupby(blocks).agg(["sum", "size"]).to_numpy()
    draw = np.random.default_rng(0).integers(0, len(totals), (3000, len(totals)))
    means = totals[draw, 0].sum(axis=1) / totals[draw, 1].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


class RankingModel:
    """Trains, tests, saves and loads the stock ranking for one horizon."""

    def __init__(self, model_dir: Path, horizon: int) -> None:
        self.horizon = horizon
        self.path = Path(model_dir).resolve() / f"_ranking_{horizon}d.json"
        self.meta_path = self.path.with_suffix(".meta.json")
        self.periods_path = self.path.with_suffix(".periods.parquet")

    def train_and_save(self, panel: pd.DataFrame, sectors: dict[str, str],
                       index: pd.DataFrame) -> RankingReport:
        """Walk-forward test against the index fund's prices, then a final fit on all known outcomes."""
        returns = add_forward_returns(panel, self.horizon)
        scored = walk_forward(panel, returns, self.horizon)
        scored["sector"] = scored["ticker"].map(sectors)
        scored["index"] = scored["date"].map(holding_returns(index, self.horizon))
        scored = scored.dropna(subset=["index"])
        until = str(panel["date"].max().date())
        report = summarise(scored, self.horizon, until)
        blocks = {name: asdict(summarise(scored, self.horizon, until, block))
                  for name, block in BLOCKS.items()}
        worst = summarise(scored.assign(score=-scored["score"]), self.horizon, until)
        model = _fit(panel, _targets(panel, returns), returns.notna())
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with _get_lock("_ranking"):
            temp = self.path.with_name(f"{self.path.stem}.tmp.json")
            model.save(temp)
            meta = {"sha256": _sha256(temp), "features": RANKING_FEATURES, "method": _METHOD,
                    "blocks": blocks, "worst": asdict(worst), **asdict(report)}
            os.replace(temp, self.path)
            period_results(scored).to_parquet(self.periods_path)
            self.meta_path.write_text(json.dumps(meta, indent=2))
        return report

    def worst_report(self) -> RankingReport | None:
        """What the lowest-ranked stocks earned in the same test."""
        meta = self._meta()
        return meta and RankingReport(**meta["worst"])

    def periods(self) -> pd.DataFrame:
        """Tested return of every holding period: one column per block, `picks`, `average`,
        `index` and `start`."""
        return pd.read_parquet(self.periods_path)

    def report(self) -> RankingReport | None:
        """The saved report, or None if there is no usable model."""
        meta = self._meta()
        return meta and RankingReport(**{f.name: meta[f.name] for f in fields(RankingReport)})

    def block_reports(self) -> dict[str, BlockReport]:
        """The saved report of every block; empty if there is no usable model."""
        meta = self._meta()
        return {name: BlockReport(**r) for name, r in meta["blocks"].items()} if meta else {}

    def _meta(self) -> dict | None:
        if not (self.path.exists() and self.meta_path.exists()):
            return None
        meta = json.loads(self.meta_path.read_text())
        usable = meta["features"] == RANKING_FEATURES and set(meta.get("blocks", ())) == set(BLOCKS)
        usable = usable and meta.get("method") == _METHOD and "worst" in meta and self.periods_path.exists()
        return meta if usable else None

    def age_days(self) -> float:
        report = self.report()
        if report is None:
            return float("inf")
        trained = datetime.fromisoformat(report.trained_at)
        return (datetime.now(timezone.utc) - trained).total_seconds() / 86400

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        """Predicted rank for each row; higher is better."""
        return self._load().predict(rows[RANKING_FEATURES])

    def effects(self, rows: pd.DataFrame) -> pd.DataFrame:
        """How much each input moved each row's score."""
        return self._load().effects(rows[RANKING_FEATURES])

    def _load(self) -> _Ensemble:
        with _get_lock("_ranking"):
            if json.loads(self.meta_path.read_text())["sha256"] != _sha256(self.path):
                raise MLError(f"ranking model h={self.horizon}d failed its integrity check")
            return _Ensemble.load(self.path)
