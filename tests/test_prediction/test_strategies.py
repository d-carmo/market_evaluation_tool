"""Strategy tests: company accounts, valuation, portfolio returns and paper portfolios."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from data.accounts import parse_filings, split_adjusted
from prediction import strategies as st
from storage.orm_models import Base
from storage.repository import PaperRepository

DAYS = pd.bdate_range("2020-01-01", periods=700)


def _fact(accn, form, filed, start, end, val):
    return {"accn": accn, "form": form, "filed": filed, "start": start, "end": end, "val": val}


def test_twelve_month_totals_come_from_year_to_date_reports():
    income = [
        _fact("k1", "10-K", "2022-02-01", "2021-01-01", "2021-12-31", 100),
        _fact("q2", "10-Q", "2022-08-01", "2022-04-01", "2022-06-30", 35),    # the quarter alone
        _fact("q2", "10-Q", "2022-08-01", "2022-01-01", "2022-06-30", 60),
        _fact("q2", "10-Q", "2022-08-01", "2021-01-01", "2021-06-30", 45),
    ]
    assets = [{"accn": "q2", "form": "10-Q", "filed": "2022-08-01", "end": e, "val": v}
              for e, v in (("2021-12-31", 900), ("2022-06-30", 1000))]
    table = parse_filings({"us-gaap": {"NetIncomeLoss": {"units": {"USD": income}},
                                       "Assets": {"units": {"USD": assets}}}})
    assert table["income"].tolist() == [100, 115]
    assert table["assets"].iloc[-1] == 1000 and table["filed"].iloc[-1] == pd.Timestamp("2022-08-01")


def test_shares_follow_later_splits_and_share_classes():
    filings = pd.DataFrame({"filed": pd.to_datetime(["2020-01-01", "2022-01-01"]), "shares": [10.0, 40.0]})
    splits = pd.Series([4.0], index=pd.to_datetime(["2021-01-01"]))
    assert split_adjusted(filings, splits, 5.0, 200.0).tolist() == [40, 40]
    assert split_adjusted(filings, splits, 5.0, 300_000.0).tolist() == [60_000, 60_000]


def _market(n=8):
    drift = np.linspace(-0.001, 0.001, n)
    closes = pd.DataFrame({f"S{i}": 100 * np.exp(d * np.arange(len(DAYS))) for i, d in enumerate(drift)},
                          index=DAYS)
    joined = {t: pd.Timestamp("2000-01-01") for t in closes}
    return st.Market(closes.shift(1).fillna(100), closes, joined, dict.fromkeys(closes, "x"))


def _accounts(market, income):
    filings = pd.DataFrame([
        {"ticker": t, "filed": f, "income": income.get(t, 5.0), "cash_flow": 6.0, "equity": 50.0,
         "assets": 100.0, "shares": 1.0}
        for t in market.closes for f in pd.date_range("2019-12-01", "2022-09-01", freq="91D")])
    prices = pd.DataFrame([{"ticker": t, "date": d, "price": market.closes.loc[d, t]}
                           for t in market.closes for d in market.month_ends()])
    return filings, prices


def test_measures_use_only_what_was_known():
    market = _market()
    filings, prices = _accounts(market, {})
    day = market.month_ends()[15]
    before = st.measures(market, filings, prices, pd.DatetimeIndex([day]))
    filings.loc[filings["filed"] >= day, "income"] = 1e6      # filed that day or later
    changed = market.closes.copy()
    changed.loc[changed.index > day] *= 3
    after = st.measures(st.Market(market.opens, changed, market.members, market.sectors),
                        filings, prices, pd.DatetimeIndex([day]))
    pd.testing.assert_frame_equal(before, after)
    assert st.best(before, "rank_momentum", 2) == {day: ["S7", "S6"]}


def test_members_count_from_their_joining_day():
    market = _market()
    day = market.month_ends()[15]
    market.members["S7"] = day + pd.Timedelta(days=1)
    grid = st.measures(market, *_accounts(market, {}), pd.DatetimeIndex([day]))
    assert "S7" not in set(grid["ticker"])


def test_valuation_needs_both_yardsticks_to_agree():
    n = 30
    yields = {"CHEAP": [0.05] * 29 + [0.10], "DEAR": [0.05] * 29 + [0.02], "HIGH": [0.02] * 29 + [0.03],
              "LOSS": [0.05] * 29 + [-0.10], **{f"P{i}": [0.05] * n for i in range(6)}}
    grid = pd.DataFrame([{"ticker": t, "date": m, "sector": "x", **dict.fromkeys(st.YIELDS, v)}
                         for t, y in yields.items()
                         for m, v in zip(pd.date_range("2020-01-31", periods=n, freq="ME"), y)])
    last = st._add_valuation(grid).groupby("ticker")["valuation"].last()
    assert last[["CHEAP", "DEAR", "HIGH", "LOSS", "P0"]].tolist() == [
        "Undervalued", "Overvalued", "Mixed", "Unknown", "Fair"]


def test_monthly_returns_buy_at_the_next_open_and_charge_changes():
    opens = pd.DataFrame({"A": [1, 10, 11, 12.1], "B": [1, 10, 10, 20]}, index=DAYS[:4], dtype=float)
    held = {DAYS[0]: ["A"], DAYS[1]: ["A"], DAYS[2]: ["B"]}
    got = st.monthly_returns(held, opens, cost=0.01)
    assert got.tolist() == pytest.approx([0.1 - 0.01, 0.1])      # no cost for keeping A


def test_trend_uses_the_signal_from_the_start_of_the_month():
    dates = pd.date_range("2020-01-31", periods=4, freq="ME")
    up = pd.Series([True, False, True, True], index=dates)
    got = st.trend_returns(pd.Series(0.1, index=dates[1:]), pd.Series(0.01, index=dates), up)
    cost = st.TRADING_COST
    assert got.tolist() == pytest.approx([0.1, 0.01 - cost, 0.1 - cost])


def test_market_light():
    close = pd.Series(np.r_[np.linspace(100, 200, 300), np.linspace(199, 100, 100)],
                      index=DAYS[:400])
    vix = pd.Series(15.0, index=close.index)
    vix.iloc[250] = 40
    light = st.market_light(close, vix)
    assert (light.loc[close.index[240]], light.loc[close.index[250]], light.iloc[-1]) == ("green", "amber", "red")


def test_paper_value_chains_portfolios_after_costs():
    from strategies import paper_value
    opens = pd.DataFrame({"A": [9, 10, 11, 12, 13], "B": [5, 5, 5, 10, 11]}, index=DAYS[:5], dtype=float)
    value = paper_value({DAYS[0]: ["A"], DAYS[2]: ["B"]}, opens, opens + 0.5)
    keep = 1 - st.TRADING_COST
    assert value.index.tolist() == DAYS[1:5].tolist()
    assert value.iloc[0] == pytest.approx(keep * 1.05)
    assert value.iloc[-1] == pytest.approx(keep * 1.2 * keep * 1.15)
    assert paper_value({DAYS[4]: ["A"]}, opens, opens).empty       # not bought yet


def test_paper_portfolios_renew_on_schedule():
    from strategies import _due
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    start = pd.Timestamp("2026-12-30")
    with Session(engine) as db:
        repo = PaperRepository(db)
        assert _due("momentum", repo.last_formed("momentum"), start)
        repo.add("momentum", start.to_pydatetime(), ["A", "B"])
        assert repo.last_formed("momentum") == start and repo.all() == {"momentum": {start: ["A", "B"]}}
    assert not _due("momentum", start, pd.Timestamp("2026-12-31"))
    assert _due("momentum", start, pd.Timestamp("2027-01-04"))
    assert not _due("rebound", start, pd.Timestamp("2027-01-05")) and _due("rebound", start, pd.Timestamp("2027-01-06"))
    assert not _due("index", start, pd.Timestamp("2028-01-01"))


def _coins(n=900):
    days = pd.date_range("2022-01-01", periods=n)
    rise = 100 * 1.004 ** np.arange(n)
    fall = np.r_[rise[:600], rise[600] * 0.99 ** np.arange(n - 600)]
    closes = pd.DataFrame({"BTC-USD": rise, "ETH-USD": fall}, index=days)
    return closes.shift(1).fillna(100), closes


def test_crypto_trend_leaves_a_falling_coin():
    from prediction import crypto_strategies as crypto
    opens, closes = _coins()
    months = pd.DatetimeIndex(pd.date_range("2022-01-31", "2024-05-31", freq="ME"))
    returns = crypto.monthly(opens, closes, months, pd.Series(0.001, index=months))
    assert returns["bitcoin_trend"].tail(3).tolist() == pytest.approx(returns["bitcoin"].tail(3).tolist())
    assert returns["ethereum"].iloc[-1] < -0.2 and returns["ethereum_trend"].iloc[-1] == pytest.approx(0.001)
    assert crypto.holdings(closes, "CASH") == {
        "bitcoin": ["BTC-USD"], "bitcoin_trend": ["BTC-USD"],
        "ethereum": ["ETH-USD"], "ethereum_trend": ["CASH"]}


def test_crypto_report_uses_the_same_months_and_flags_crashes():
    from api.schemas import CryptoReportSchema
    from prediction import crypto_strategies as crypto
    opens, closes = _coins()
    months = pd.DatetimeIndex(pd.date_range("2022-01-31", "2024-05-31", freq="ME"))
    returns = crypto.monthly(opens, closes, months, pd.Series(0.001, index=months))
    index = pd.Series(0.01, index=months[1:])
    report = crypto.report(closes, returns, index)
    assert len({(s["recent"]["since"], s["recent"]["months"]) for s in report["strategies"]}) == 1
    assert report["shock_on"] is None
    assert report["shares"][0]["growth"] == pytest.approx(1.01 ** 12 - 1)
    closes.iloc[-2:, 0] *= 0.9
    crashed = crypto.report(closes, returns, index)
    assert crashed["shock_on"] == str(closes.index[-2].date())
    CryptoReportSchema.model_validate({**crashed, "holdings": crypto.holdings(closes, "CASH")})


def test_usual_ranges_hold_most_moves_and_follow_volatility():
    from prediction.crypto_strategies import usual_ranges
    rng = np.random.default_rng(0)
    days = pd.date_range("2020-01-01", periods=1500)
    daily = rng.normal(0, 0.02, (1500, 2)) * [1, 3]            # B moves three times as much
    closes = pd.DataFrame(np.exp(daily.cumsum(axis=0)), index=days, columns=["A", "B"])
    ranges = usual_ranges(closes)
    a, b = ({r["days"]: r for r in ranges[c]} for c in "AB")
    assert a[7]["low"] < 0 < a[7]["high"]
    assert b[7]["high"] - b[7]["low"] > 2 * (a[7]["high"] - a[7]["low"])
    assert a[30]["high"] > a[3]["high"]


def test_short_lists_limit_each_sector():
    grid = pd.DataFrame({"date": [DAYS[0]] * 5, "ticker": list("abcde"), "sector": list("xxxyy"),
                         "rank": [1.0, 0.9, 0.8, 0.7, 0.6]})
    assert st.best(grid, "rank", 3, per_sector=2) == {DAYS[0]: ["a", "b", "d"]}


def test_odds_count_gains_and_wins_over_the_index():
    dates = pd.date_range("2024-01-31", periods=4, freq="ME")
    mine, index = pd.Series([0.02, -0.01, 0.03, 0.01], dates), pd.Series([0.01, -0.02, 0.04, 0.01], dates)
    got = st.odds(mine, index)
    assert (got["n"], got["gain"], got["beat"]) == (4, 0.75, 0.5)        # a tie does not beat it
    assert got["same"] == 0.25 and got["lead_low"] <= got["lead"]
    assert got["lead"] == pytest.approx(0.0025) and got["average"] == pytest.approx(0.0125)
    assert st.odds(mine, index.iloc[:0]) is None
