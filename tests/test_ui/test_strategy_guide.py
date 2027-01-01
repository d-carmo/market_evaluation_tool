"""The Guide's suggestions follow the tests and the market."""
from __future__ import annotations

import pytest

from ui import strategy_guide as guide


def _result(growth, lead, drop=-0.3, months=100):
    return {"growth": growth, "lead_index": lead, "worst_drop": drop, "months": months}


def _report(light="red", gap=-0.006, momentum=(0.03, -0.02, 0.1), rebound=(0.06, -0.02, 0.2),
            coin_gap=-0.25, bitcoin_trend=0.23, ethereum_trend=0.21):
    down = coin_gap < 0
    return {
        "strategies": [{"name": n, "longest": r} for n, r in {
            "index": _result(0.1, (0, 0, 0), -0.51, 400), "momentum": _result(0.17, momentum),
            "quality_value": _result(0.12, (-0.01, -0.04, 0.02)), "trend": _result(0.09, (-0.01, -0.05, 0.02)),
            "rebound": _result(0.2, rebound)}.items()],
        "funds": [{"ticker": "MTUM", "strategy": "momentum"}, {"ticker": "QUAL", "strategy": "quality_value"}],
        "light": {"now": light, "index_vs_average": gap,
                  "states": [{"light": light, "chance_up": 0.59, "bad_month": -0.11}]},
        "companies": [{"ticker": "A", "sector": "Energy"}],
        "holdings": {"momentum": ["A"], "quality_value": ["A"], "trend": ["CASH" if light == "red" else "SPY"]},
        "crypto": {
            "strategies": [{"name": n, "recent": _result(g, (0.05, -0.1, 0.4), -0.7)} for n, g in {
                "index": 0.14, "bitcoin": 0.27, "bitcoin_trend": bitcoin_trend, "ethereum": 0.13,
                "ethereum_trend": ethereum_trend}.items()],
            "coins": [{"ticker": "BTC-USD", "price": 75_000, "vs_average": coin_gap},
                      {"ticker": "ETH-USD", "price": 2_000, "vs_average": coin_gap}],
            "holdings": {f"{n}_trend": ["CASH"] if down else [n] for n in ("bitcoin", "ethereum")}},
    }


def _by_name(report):
    return {s.strategy: s for s in guide.suggest(report)}


def test_only_strategies_ahead_of_the_index_get_money():
    s = _by_name(_report())
    assert s["index"].stance == guide.CORE
    assert s["momentum"].stance == guide.SMALL
    assert s["quality_value"].stance == guide.SKIP
    assert s["rebound"].stance == guide.SKIP            # ahead, but weekly trading needs proof
    assert _by_name(_report(rebound=(0.06, 0.01, 0.2)))["rebound"].stance == guide.SMALL


def test_trend_strategies_follow_the_market():
    down, up = _by_name(_report()), _by_name(_report(light="green", gap=0.08, coin_gap=0.25))
    assert down["trend"].stance == guide.WAIT and "close call" in down["trend"].now
    assert up["trend"].stance == guide.SWAP and "close call" not in up["trend"].now
    assert down["bitcoin_trend"].stance == guide.WAIT and "$100,000" in down["bitcoin_trend"].now
    assert up["bitcoin_trend"].stance == guide.SMALL and "$60,000" in up["bitcoin_trend"].now
    assert down["ethereum_trend"].stance == guide.SKIP   # Bitcoin did better


@pytest.mark.parametrize("comfort", guide.MIXES)
def test_mixes_add_up_and_leave_out_what_is_skipped(comfort):
    for report in (_report(), _report(momentum=(-0.01, -0.05, 0.02), bitcoin_trend=0.1),
                   {**_report(), "crypto": None}):
        suggestions = guide.suggest(report)
        mix = guide.mix_for(comfort, suggestions)
        assert sum(mix.values()) == 100
        assert not {s.strategy for s in suggestions if s.stance == guide.SKIP} & set(mix)


def test_every_time_frame_has_a_best_guess():
    rows = dict(guide.by_time(_report()))
    assert "59%" in rows["30 days"] and "11%" in rows["30 days"]


def _option(name, gain, beat, proven=False, in_cash=False):
    return {"days": 7, "name": name, "proven": proven, "in_cash": in_cash, "recent": {"gain": gain, "beat": beat}}


def test_odds_rank_proven_first_and_leave_out_what_stays_in_cash():
    report = {"odds": [_option("index", 0.58, 0), _option("picks", 0.55, 0.52), _option("spread", 0.5, 0.51, proven=True),
                       _option("trend", 0.9, 0.6, in_cash=True)]}
    assert [o["name"] for o in guide.ranked_odds(report, 7)] == ["spread", "index", "picks", "trend"]
    gain, beat = guide.best_odds(report, 7)
    assert (gain["name"], beat["name"]) == ("index", "picks")
    assert guide.best_odds(report, 3) is None
