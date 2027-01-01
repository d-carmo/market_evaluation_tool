"""Reasons shown for a pick are the model's own."""
import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from api.schemas import SuggestionSchema
from prediction import crypto_strategies as crypto
from prediction import ranking
from prediction.reasons import _FACTORS, explain
from storage.orm_models import Base, SuggestionORM
from storage.repository import SuggestionRepository
from ui.components.reasons import main_reasons, rank_change, shared_theme


def _rows(**values):
    base = dict.fromkeys(ranking.RANKING_FEATURES, 0.1)
    return pd.DataFrame([{**base, **values}, {**base, "from_high": -0.02}])


def test_effects_add_up_to_the_score():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, len(ranking.RANKING_FEATURES))), columns=ranking.RANKING_FEATURES)
    model = ranking._Ensemble([xgb.train({"seed": s, "max_depth": 2}, xgb.DMatrix(X, X["from_high"]), 5) for s in (1, 2)])
    effects = model.effects(X)
    gap = model.predict(X) - effects.sum(axis=1)
    assert np.allclose(gap, gap.iloc[0], atol=1e-4)             # only the base, equal for all, is missing
    assert effects["from_high"].abs().mean() > effects["vol"].abs().mean()


def test_reasons_are_relative_to_other_stocks_and_sorted():
    effects = pd.DataFrame(0.0, [0, 1], ranking.RANKING_FEATURES)
    effects.loc[0, ["from_high", "mom_120", "earn_surprise"]] = 0.03, 0.01, -0.02
    effects["mkt_vol"] = 5.0                                    # the same for all, so no reason
    why = explain(_rows(from_high=-0.63, mom_120=-0.4, earn_surprise=-7.0), effects)[0]
    assert [r["factor"] for r in why["for"]] == ["high", "half_year"]
    assert why["for"][0]["text"] == "63% below its one-year high" and why["for"][0]["share"] == 0.75
    assert why["for"][1]["text"] == "Down 40% in 6 months"
    assert why["against"][0]["text"].startswith("Last earnings 7% below forecasts")


def test_unknown_values_give_no_reason():
    effects = pd.DataFrame(0.0, [0, 1], ranking.RANKING_FEATURES)
    effects.loc[0, "mom_250"] = 1.0
    assert explain(_rows(mom_250=np.nan), effects)[0]["for"] == []


def test_every_grouped_input_exists():
    used = [c for columns, _ in _FACTORS.values() for c in columns]
    assert set(used) <= set(ranking.RANKING_FEATURES) and len(used) == len(set(used))


def _row(day, ticker, rank, pick=True, reasons=None):
    when = datetime(2027, 1, day)
    return SuggestionORM(generated_at=when, bar_at=when, horizon_days=7, ticker=ticker, rank=rank, n_ranked=9,
                         is_pick=pick, in_watchlist=False, price=1.0, reasons=reasons)


def test_previous_ranking_and_api_format():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    why = {"for": [{"factor": "high", "text": "x", "share": 1.0}], "against": []}
    with Session(engine) as db:
        repo = SuggestionRepository(db)
        db.add(_row(4, "A", 1))
        assert repo.previous_ranks(7) is None
        db.add_all([_row(5, "B", 1, reasons=json.dumps(why)), _row(5, "A", 3, pick=False)])
        assert repo.previous_ranks(7) == (datetime(2027, 1, 4), {"A": (1, True)})
        shown = SuggestionSchema.model_validate(repo.latest(7)[0]).model_dump(by_alias=True)
        assert shown["reasons"] == why
        assert SuggestionSchema.model_validate(repo.latest(7)[1]).reasons is None


def test_rank_change_and_shared_theme():
    assert [rank_change(3, p, True) for p in (None, 3, 9, 1)] == ["New", "Same", "▲ from 9", "▼ from 1"]
    assert rank_change(3, None, False) == "—"
    def pick(*factors): return {"reasons": {"for": [{"factor": f, "text": f} for f in factors]}}
    assert shared_theme([pick("high", "week"), pick("high"), pick("year")]) == "far from their one-year high (2 of 3)"
    assert shared_theme([pick("high"), pick("year"), {"reasons": None}]) is None
    assert main_reasons(pick("a", "b", "c")["reasons"]) == "a; b" and main_reasons(None) == "—"


def test_crypto_every_start_stays_in_cash_below_the_average():
    index = pd.date_range("2024-01-01", periods=400)
    price = pd.Series(np.r_[np.linspace(100, 300, 300), np.linspace(150, 50, 100)], index)
    prices = pd.DataFrame({c: price for c in set(crypto.STRATEGIES.values())})
    got = crypto.every_start(prices, prices, 7, pd.Series([0.003], [index[0]]))
    assert got["bitcoin"][index[250]] == pytest.approx(price[index[257]] / price[index[251]] - 1 - crypto.CRYPTO_COST)
    assert got["bitcoin_trend"][index[250]] == got["bitcoin"][index[250]]
    assert got["bitcoin_trend"][index[350]] == pytest.approx(0.0007)
    assert index[100] not in got["bitcoin_trend"].index       # no 200-day average yet
