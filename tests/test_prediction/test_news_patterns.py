"""News patterns: which cases count, when they are bought, and how they are scored."""
import numpy as np
import pandas as pd
import pytest

from prediction import news_patterns as patterns

OLD = pd.Timestamp("2000-01-01")


def _market(jump_day=60, jump=0.10, n=100):
    """20 calm stocks; A jumps on one day and then climbs 1% a day."""
    index = pd.bdate_range("2024-01-01", periods=n)
    rng = np.random.default_rng(1)
    daily = pd.DataFrame(rng.normal(0, 0.005, (n, 20)), index, [chr(65 + i) for i in range(20)])
    daily.loc[index[jump_day], "A"] = jump
    daily.loc[index[jump_day + 1:], "A"] = 0.01
    closes = 100 * (1 + daily).cumprod()
    return closes.shift(1).fillna(100), closes, index


def _counts(day, number, before=5):
    days = pd.date_range("2023-10-01", "2024-07-01")
    counts = pd.DataFrame(0, days, ["A"])
    counts.loc[day - pd.Timedelta(days=10), "A"] = before
    counts.loc[day, "A"] = number
    return counts


@pytest.mark.parametrize("number, before, joined, found", [
    (3, 5, OLD, 1), (2, 5, OLD, 0),             # enough headlines that day
    (3, 0, OLD, 0),                             # the press does not follow this company
    (3, 5, pd.Timestamp("2025-01-01"), 0),      # not in the index yet
])
def test_company_moves(number, before, joined, found):
    _, closes, index = _market()
    moves = patterns.company_moves(closes, _counts(index[60], number, before),
                                   {**dict.fromkeys(closes, OLD), "A": joined}, OLD)
    assert len(moves) == found
    if found:
        assert moves["ticker"][0] == "A" and moves["event_on"][0] == index[60] and moves["size"][0] > 3


def test_company_case_is_bought_at_the_next_open():
    opens, closes, index = _market()
    members = dict.fromkeys(closes, OLD)
    moves = patterns.company_moves(closes, _counts(index[60], 3), members, OLD)
    case = patterns.company_cases(moves, opens, closes, members).set_index("days").loc[7]
    assert case["result"] == pytest.approx(closes["A"].iloc[65] / opens["A"].iloc[61] - 1)
    assert case["result"] == pytest.approx(1.01 ** 5 - 1)
    assert case["direction"] == 1 and case["pattern"] == "company"


def test_unfinished_periods_have_no_result():
    opens, closes, index = _market(jump_day=97)
    members = dict.fromkeys(closes, OLD)
    moves = patterns.company_moves(closes, _counts(index[97], 3), members, OLD)
    cases = patterns.company_cases(moves, opens, closes, members)
    assert len(cases) == 3 and cases["result"].isna().all()


def _events(rows):
    out = pd.DataFrame(rows, columns=["date", "kind", "name", "ticker", "change"])
    return out.assign(date=pd.to_datetime(out["date"]))


def test_launch_expects_a_fall():
    index = pd.date_range("2023-01-01", "2024-02-20")
    closes = pd.DataFrame({"X-USD": 100.0}, index)
    closes.loc["2024-01-15":, "X-USD"] = 80.0
    cases = patterns.launch_cases(
        _events([("2024-01-10", "launch", "ETF", "X-USD", None), ("2024-02-18", "launch", "Next", "X-USD", None),
                 ("2024-01-10", "launch", "Unknown", "Y-USD", None)]), closes, index[-1])
    first = cases.iloc[0]
    assert (first["days"], first["direction"], first["usual"]) == (7, -1, 0)
    assert first["result"] == pytest.approx(-0.2)
    assert cases.iloc[2:]["result"].isna().all()


def test_banks_only_after_rises():
    close = pd.Series(np.linspace(100, 120, 300), pd.bdate_range("2023-01-02", periods=300))
    days = close.index[[270, 280, 299]]
    cases = patterns.bank_cases(_events([(days[0], "fed", "", "", 25), (days[1], "fed", "", "", -25),
                                         (days[2], "fed", "", "", 25)]), close, "XLF")
    assert list(cases["event_on"]) == [days[0], days[2]]
    assert cases["result"][0] == pytest.approx(close.iloc[271] / close.iloc[270] - 1)
    assert np.isnan(cases["result"][1])


def test_fed_talk_counts_only_the_fed():
    day = pd.Timestamp("2024-05-01")
    texts = (["powell signals rate hike"] * 10
             + ["shoppers fed up with price hikes", "ecb hikes rates", "fed officials meet"])
    talk = patterns.fed_talk(pd.DataFrame({"day": day, "headline": texts}), day + pd.Timedelta(days=9))
    assert np.isnan(talk[day])                                   # less than a week of headlines
    assert talk[day + pd.Timedelta(days=6)] == pytest.approx(-10 / 15)
    assert talk[day + pd.Timedelta(days=9)] == 0


def test_rise_talk_runs_to_the_day_before_the_meeting():
    index = pd.bdate_range("2023-01-02", "2024-04-30")
    close = pd.Series(np.arange(len(index)) + 100.0, index)
    talk = pd.Series(0.0, pd.date_range("2023-01-01", "2024-04-30"))
    talk["2024-02-20":] = -0.6
    events = _events([("2024-01-31", "fed", "", "", 0), ("2024-03-20", "fed", "", "", 0),
                      ("2024-05-01", "fed", "", "", None)])
    cases = patterns.rise_talk_cases(events, talk, close, close, "QQQ")
    assert cases["event_on"][0] == pd.Timestamp("2024-02-20")
    assert cases["result"][0] == pytest.approx(close["2024-03-19"] / close["2024-02-21"] - 1)
    assert np.isnan(cases["result"][1])                          # the meeting is still ahead


def test_record_counts_in_the_expected_direction():
    cases = pd.DataFrame({"pattern": "x", "ticker": "A", "event_on": pd.date_range("2024-01-15", periods=6, freq="MS"),
                          "days": 7, "direction": -1, "detail": "", "usual": 0.01,
                          "result": [-0.02, -0.02, -0.02, 0.01, 0.01, np.nan]})
    got = patterns.record(cases)
    assert got["n"] == 5 and got["right"] == 0.6
    assert got["lead"] == pytest.approx(0.018)
    assert got["low"] < got["lead"] < got["high"]
    assert patterns.record(cases.iloc[5:]) == {"n": 0}


def test_rate_outlook_uses_the_bill_rate():
    dates = pd.date_range("2000-01-31", periods=200, freq="42D")
    change = np.resize([25.0, 0, 0, -25.0], 200)
    events = _events([(d, "fed", "", "", c) for d, c in zip(dates, change)]
                     + [(dates[-1] + pd.Timedelta(days=42), "fed", "", "", None)])
    level = 3 + pd.Series(change, dates).cumsum() / 100
    days = pd.date_range(dates[0] - pd.Timedelta(days=60), dates[-1] + pd.Timedelta(days=41))
    ahead = pd.Series([*change[1:], 25.0], dates).reindex(days, method="ffill").fillna(25)
    bills = level.shift(1, freq="D").reindex(days, method="ffill").fillna(3) + ahead / 100
    got = patterns.rate_outlook(events, bills, level, days[-1], pd.Timestamp("2018-01-01"))
    assert got["call"] == "rise" and got["days_left"] == 1
    assert got["right"] > 0.95 and got["hold_share"] == pytest.approx(0.5, abs=0.05)
