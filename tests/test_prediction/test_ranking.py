"""Stock ranking, earnings features, suggestions storage and scoring."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from data.earnings import parse_earnings
from data.models import EnrichedData
from prediction import ranking
from prediction.ranking import EARNINGS_FEATURES, RANKING_FEATURES, RankingModel, build_ranking_panel
from storage.orm_models import Base, SuggestionORM
from storage.repository import SuggestionRepository
from tests.test_analysis.conftest import make_enriched

N_STOCKS, N_BARS = 32, 900
JOINED = pd.Timestamp("2000-01-01")
MEMBERS = {f"S{i:02d}": JOINED for i in range(N_STOCKS)}
SECTORS = {f"S{i:02d}": f"sector {i // 8}" for i in range(N_STOCKS)}


def _stock(i: int) -> EnrichedData:
    """Stocks drift up in proportion to their number, so high numbers should rank first."""
    noise = np.random.default_rng(i).normal(0, 0.01, N_BARS)
    close = 100 * np.exp(np.cumsum(noise + (i - N_STOCKS / 2) * 0.0004))
    data = make_enriched(n=N_BARS, ticker=f"S{i:02d}")
    index = pd.bdate_range("2021-01-01", periods=N_BARS, tz="UTC")
    return replace(data, df=data.df.set_index(index).assign(
        close=close, open=close, high=close * 1.01, low=close * 0.99))


@pytest.fixture(scope="module")
def stocks():
    return {f"S{i:02d}": _stock(i) for i in range(N_STOCKS)}


@pytest.fixture(scope="module")
def earnings():
    times = pd.DatetimeIndex(["2022-03-01 16:05", "2022-06-01 08:00", "2023-01-10 16:05"],
                             tz="America/New_York")
    return parse_earnings("S00", pd.DataFrame({"Surprise(%)": [10.0, -400.0, np.nan]}, index=times))


@pytest.fixture(scope="module")
def panel(stocks, earnings):
    return build_ranking_panel(stocks, earnings, MEMBERS)


def _fund(panel):
    """An index fund that earns 0.01% a day."""
    days = pd.DatetimeIndex(np.sort(panel["date"].unique()))
    price = 100 * 1.0001 ** np.arange(len(days))
    return pd.DataFrame({"open": price, "close": price}, index=days)


@pytest.fixture(scope="module")
def trained(panel, tmp_path_factory):
    path = tmp_path_factory.mktemp("ranking")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ranking, "_TREES", 40)
        patch.setattr(ranking, "MIN_STOCKS", 30)
        patch.setattr(ranking, "N_PICKS", 3)
        report = RankingModel(path, 7).train_and_save(panel, SECTORS, _fund(panel))
    return path, report


def test_after_hours_reports_are_usable_the_next_day(earnings):
    assert (earnings["available"] - earnings["day"]).dt.days.tolist() == [1, 0, 1]
    assert earnings["surprise"].tolist()[:2] == [10.0, -50.0]


def test_earnings_are_not_known_early(panel):
    rows = panel[panel["ticker"] == "S00"].set_index("date")
    assert np.isnan(rows.loc["2022-03-01", "earn_surprise"])      # reported after the close
    assert rows.loc["2022-03-02", "earn_surprise"] == 10.0
    assert rows.loc["2022-06-01", "earn_surprise"] == -50.0       # before the open
    assert rows.loc["2022-05-25", "earn_next"] == 7
    assert np.isnan(rows.loc["2022-05-10", "earn_next"])          # date not public yet
    assert panel.loc[panel["ticker"] == "S01", EARNINGS_FEATURES].isna().all().all()


def test_features_do_not_look_ahead(stocks, earnings, panel):
    cut = pd.Timestamp("2023-03-01")
    past = build_ranking_panel(
        {t: replace(d, df=d.df[d.df.index.tz_localize(None) <= cut]) for t, d in stocks.items()},
        earnings, MEMBERS)
    expected = panel[panel["date"] <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(past[RANKING_FEATURES], expected[RANKING_FEATURES])


def test_model_finds_a_real_pattern_and_reports_it(panel, trained):
    path, report = trained
    assert report.edge > 0 and report.edge_low <= report.edge <= report.edge_high
    assert report.picks_return > report.index_return == pytest.approx(0.0004, abs=0.0001)
    latest = panel[panel["date"] == panel["date"].max()]
    scores = pd.Series(RankingModel(path, 7).score(latest), index=latest["ticker"])
    assert scores["S28":].mean() > scores[:"S03"].mean()
    assert RankingModel(path, 7).age_days() < 1
    assert RankingModel(path, 30).report() is None


def test_walk_forward_only_trains_on_the_past(panel, monkeypatch):
    seen = []
    class Model:
        def predict(self, X): return np.zeros(len(X))
    def fake_fit(panel, target, rows):
        seen.append(panel.loc[rows, "date"].max())
        return Model()
    monkeypatch.setattr(ranking, "_fit", fake_fit)
    from prediction.pooled import add_forward_returns
    scored = ranking.walk_forward(panel, add_forward_returns(panel, 30), 30)
    starts = [pd.Timestamp(y, 1, 1) for y in sorted(scored["date"].dt.year.unique())]
    assert all(last + pd.Timedelta(days=30) < start for last, start in zip(seen, starts))


@pytest.mark.parametrize("edge, low, verdict", [
    (0.004, 0.002, "proven"), (0.004, -0.001, "weak"), (0.0005, 0.0001, "none")])
def test_verdict_counts_trading_costs(trained, edge, low, verdict):
    assert replace(trained[1], edge=edge, edge_low=low, fair_edge=0.004).verdict == verdict


def test_suggest_marks_picks_and_keeps_the_watchlist(panel, trained, monkeypatch):
    import suggestions
    from suggestions import _latest_rows, _suggest
    monkeypatch.setattr(suggestions, "N_PICKS", 3)
    rows = _suggest(_latest_rows(panel), RankingModel(trained[0], 7), {"S00"}, SECTORS)
    assert [r.rank for r in rows if r.is_pick] == [1, 2, 3]
    mine = next(r for r in rows if r.ticker == "S00")
    assert mine.in_watchlist and not mine.is_pick and mine.n_ranked == N_STOCKS


def _row(bar: datetime, ticker: str, horizon: int = 7) -> SuggestionORM:
    return SuggestionORM(generated_at=bar, bar_at=bar, horizon_days=horizon, ticker=ticker, rank=1,
                         n_ranked=2, is_pick=True, in_watchlist=False, price=1.0)


def test_scoring_and_live_record():
    from suggestions import score_past
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    today = datetime.combine(datetime.now(timezone.utc).date(), datetime.min.time())
    index = pd.date_range(end=today, periods=21, tz="UTC")
    fund = pd.DataFrame({"open": 50.0, "close": np.linspace(50, 60, 21)}, index=index)
    history = {t: pd.DataFrame({"open": c, "close": c}, index=index)
               for t, c in (("A", np.linspace(100, 120, 21)), ("B", 100.0))}
    with Session(engine) as db:
        repo = SuggestionRepository(db)
        old, recent = today - timedelta(days=20), today - timedelta(days=7)
        repo.replace_for_bar(old, [_row(old, "A")])
        repo.replace_for_bar(old, [_row(old, "A")])          # a second run replaces the first
        repo.replace_for_bar(recent, [_row(recent, "A")])    # target is today: not final yet
        assert score_past(repo, history, fund) == 1
        assert repo.live_record(7) == {
            "n": 1, "picks_return": pytest.approx(107 / 101 - 1),   # bought at the next open
            "index_return": pytest.approx((50 + 7 * 0.5) / 50 - 1),
            "picks_up": 1.0}
        assert len(repo.unscored()) == 1
        assert repo.latest(7)[0].bar_at == recent


def test_universe_file():
    from suggestions import load_universe
    universe = load_universe()
    assert len(universe) >= 495 and universe["TSLA"] == pd.Timestamp("2020-12-21")
    assert "GOOGL" in universe and "GOOG" not in universe


def test_stocks_only_count_from_the_day_they_joined(stocks, earnings, monkeypatch):
    from prediction.pooled import add_forward_returns
    joined = pd.Timestamp("2023-06-01")
    members = {**MEMBERS, "S31": joined}
    del members["S30"]
    panel = build_ranking_panel(stocks, earnings, members)
    returns = add_forward_returns(panel, 7)
    target = ranking._targets(panel, returns)
    late = panel["ticker"] == "S31"
    assert target[late & (panel["date"] < joined)].isna().all()
    assert target[late & (panel["date"] >= joined)].notna().any()
    assert target[panel["ticker"] == "S30"].isna().all()
    monkeypatch.setattr(ranking, "_TREES", 5)
    scored = ranking.walk_forward(panel, returns, 7)
    assert "S30" not in set(scored["ticker"])
    assert scored.loc[scored["ticker"] == "S31", "date"].min() >= joined


def test_non_members_get_a_rank_but_are_never_picks(panel, trained, monkeypatch):
    import suggestions
    monkeypatch.setattr(suggestions, "N_PICKS", 3)
    latest = suggestions._latest_rows(panel)
    model = RankingModel(trained[0], 7)
    best = latest.loc[model.score(latest).argmax(), "ticker"]
    latest["member"] = latest["ticker"] != best
    rows = suggestions._suggest(latest, model, {best}, SECTORS)
    assert (rows[0].ticker, rows[0].rank, rows[0].is_pick) == (best, 1, False)
    assert [r.rank for r in rows if r.is_pick] == [1, 2, 3]
    assert rows[0].n_ranked == N_STOCKS - 1


def test_results_assume_buying_at_the_next_open(panel, stocks, monkeypatch):
    from prediction.pooled import add_forward_returns
    monkeypatch.setattr(ranking, "_TREES", 5)
    returns = add_forward_returns(panel, 7)
    row = ranking.walk_forward(panel, returns, 7).iloc[100]
    df = stocks[row["ticker"]].df
    dates = df.index.tz_convert(None)
    i = dates.get_loc(row["date"])
    j = dates.searchsorted(row["date"] + pd.Timedelta(days=7))
    assert row["ret"] == pytest.approx(df["close"].iloc[j] / df["open"].iloc[i + 1] - 1)


def test_blocks_respect_size_and_sector_limit():
    ranked = pd.DataFrame({"date": [1] * 6 + [2] * 2, "ticker": list("ABCDEFAB"),
                           "sector": ["x", "x", "x", "y", None, None, "x", "x"]})
    chosen = ranking.in_block(ranked, ranking.Block(4, per_sector=2))
    assert "".join(ranked["ticker"][chosen]) == "ABDEAB"
    assert "".join(ranked["ticker"][ranking.in_block(ranked, ranking.Block(3))]) == "ABCAB"


def test_risk_weights_give_jumpier_stocks_less():
    vol = pd.Series([0.01, 0.02, np.nan, 0.03])
    weights = ranking.risk_weights(vol, pd.Series([1, 1, 1, 2]))
    assert weights[0] == pytest.approx(2 * weights[1])
    assert weights[1] < weights[2] < weights[0]            # unknown counts as typical
    assert weights[:3].sum() == pytest.approx(1) and weights[3] == 1


def test_block_results_use_the_suggested_sizes():
    n = ranking.MIN_STOCKS
    scored = pd.DataFrame({"date": pd.Timestamp("2026-01-05"), "ticker": [f"T{i}" for i in range(n)],
                           "sector": "x", "score": -np.arange(n), "vol": 0.02, "ret": 0.0, "index": 0.01})
    scored.loc[0, ["vol", "ret"]] = 0.04, 0.10             # best ranked, twice as jumpy
    report = ranking.summarise(scored, 7, "2026-01-05", ranking.Block(3))
    assert report.picks_return == pytest.approx(0.10 * 0.5 / 2.5)
    assert report.edge == pytest.approx(0.01) and report.chance_beat == 1


def test_block_outlook_widens_with_volatility(trained):
    report = RankingModel(trained[0], 7).block_reports()["focused"]
    calm, jumpy = report.outlook(0.02), report.outlook(0.06)
    assert calm[0] < calm[1] < calm[2] and calm[1] == jumpy[1]
    assert calm[1] == pytest.approx(report.picks_return - ranking.TRADING_COST)
    assert jumpy[2] - jumpy[0] == pytest.approx(3 * (calm[2] - calm[0]))


def test_live_blocks_count_finished_blocks_once():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    def row(day, ticker, blocks, result):
        r = _row(datetime(2026, 1, day), ticker)
        r.blocks, r.actual_return, r.index_return = blocks, result, 0.01
        return r
    with Session(engine) as db:
        db.add_all([row(1, "A", "focused,spread", 0.04), row(1, "B", "focused", 0.02),
                    row(1, "C", None, 0.5), row(2, "A", "focused", 0.1), row(2, "B", "focused", None)])
        assert SuggestionRepository(db).live_blocks(7, "focused") == {
            "n": 1, "picks_return": pytest.approx(0.03), "index_return": pytest.approx(0.01),
            "picks_up": 1.0}
        assert SuggestionRepository(db).live_blocks(30, "focused") == {"n": 0}


def test_blocks_endpoint_suggests_at_most_one_per_period(panel, trained, monkeypatch):
    import api.routes.suggestions as route
    from types import SimpleNamespace
    from suggestions import _latest_rows, _suggest
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    companies = {t: {"name": t, "sector": s} for t, s in SECTORS.items()}
    monkeypatch.setattr(route, "load_companies", lambda: companies)
    with Session(engine) as db:
        db.add_all(_suggest(_latest_rows(panel), RankingModel(trained[0], 7), set(), SECTORS))
        blocks = route.get_trade_blocks(db, SimpleNamespace(horizons=(7,), model_dir=str(trained[0])))
    assert [(b.name, len(b.stocks)) for b in blocks] == [("focused", 10), ("spread", 12)]
    assert max(pd.Series([s.sector for s in blocks[1].stocks]).value_counts()) == 3
    assert sum(b.recommended for b in blocks) <= 1
    assert all(b.outcome_low < b.outcome_average < b.outcome_high for b in blocks)
    assert (blocks[0].sell_on - blocks[0].bar_at.date()).days == 7


def test_a_lead_from_jumpier_stocks_does_not_count():
    dates = pd.date_range("2020-01-01", periods=100, freq="7D")
    rng = np.random.default_rng(0)
    rows = pd.DataFrame([(d, f"S{i:02}", 0.01 * (1 + i)) for d in dates for i in range(100)],
                        columns=["date", "ticker", "vol"])
    rows["score"] = rows["vol"]                                  # simply prefers volatile stocks
    rows["ret"] = rows["vol"] * 0.01 + rng.normal(0, 0.001, len(rows))
    rows["index"] = 0.005                                        # about what the average stock earned
    report = ranking.summarise(rows, 7, "2021-12-01")
    assert report.edge_low > 0.002                               # far ahead of the index fund
    assert abs(report.fair_edge) < 0.001 and report.verdict == "weak"


def test_scores_average_several_models_and_survive_saving(panel, tmp_path, monkeypatch):
    from prediction.pooled import add_forward_returns
    monkeypatch.setattr(ranking, "_TREES", 5)
    target = ranking._targets(panel, add_forward_returns(panel, 7))
    everything = pd.Series(True, index=panel.index)
    rows = panel[ranking.RANKING_FEATURES].tail(50)
    together = ranking._fit(panel, target, everything)
    single = []
    for seed in ranking._SEEDS:
        monkeypatch.setattr(ranking, "_SEEDS", (seed,))
        single.append(ranking._fit(panel, target, everything).predict(rows))
    assert not np.allclose(single[0], single[1])
    assert together.predict(rows) == pytest.approx(np.mean(single, axis=0))
    together.save(tmp_path / "model.json")
    assert ranking._Ensemble.load(tmp_path / "model.json").predict(rows) == pytest.approx(together.predict(rows))


def test_every_start_day_is_tested_and_saved(trained):
    path, report = trained
    periods = RankingModel(path, 7).periods()
    assert len(periods) == report.n_dates and set(periods["start"]) == {0, 1, 2, 3, 4}
    for _, group in periods.groupby("start"):
        assert np.diff(group.index).min() >= np.timedelta64(7, "D")


def test_strategy_record_averages_every_start_day():
    from strategies import _every_start
    dates = pd.bdate_range("2024-01-01", periods=120)
    periods = pd.DataFrame({"start": np.arange(120) % 5}, index=dates)
    returns = pd.Series(np.where(periods["start"] == 0, 0.05, 0.0), index=dates)      # one lucky day
    months = pd.date_range("2024-01-31", periods=5, freq="ME")
    result = _every_start(periods, returns, months)
    assert result.max() < 0.06                       # that day alone gained over 20% a month
