import json
from datetime import datetime

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ai.brief import Brief, live_record, problems, unknown_figures
from storage.orm_models import AiBriefORM, Base, SuggestionORM
from storage.repository import BriefRepository


def _brief(tickers=("A", "B", "C"), why="It fell 12% in a week."):
    return Brief(headline="h", summary="s", crypto="c", connections=[], watch=[], horizons=[
        {"days": 7, "better_odds": "index", "chance_index_up": 55, "summary": "s", "ideas": [
            {"ticker": t, "chance_beat_index": 48, "why": why, "risk": "r", "would_change": "w"} for t in tickers]}])


FACTS = {"periods": [{"days": 7, "picks, best first": [
    {"ticker": t, "reasons for": ["Down 12% in the past week"]} for t in "ABCD"]}], "price": "$1,234.56"}


def test_figures_must_come_from_the_facts():
    facts = json.dumps(FACTS)
    assert unknown_figures("Down 12% to $1,235, in 9 of 10 cases since 2022", facts) == []
    assert unknown_figures("Down 13%, or 12.4%, at $12", facts) == ["13%", "12.4%", "$12"]
    assert unknown_figures("a lead of 12 points, not 14 points", facts) == ["14 points"]


def test_problems_finds_strangers_repeats_and_invented_figures():
    assert problems(_brief(), FACTS) == []
    assert "X is not one" in problems(_brief(("A", "B", "X")), FACTS)[0]
    assert "different ideas" in problems(_brief(("A", "B", "B")), FACTS)[0]
    assert "'40%'" in problems(_brief(why="It can gain 40%."), FACTS)[0]
    assert "exactly one entry" in problems(_brief(), {"periods": [*FACTS["periods"], {
        "days": 30, "picks, best first": []}]})[0]


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = sessionmaker(engine)()
    yield session
    session.close()


def test_ideas_are_scored_with_the_results_of_the_picks(db):
    day = datetime(2026, 12, 31)
    for ticker, result in (("A", 0.03), ("B", 0.0205), ("C", None)):
        db.add(SuggestionORM(generated_at=day, bar_at=day, horizon_days=7, ticker=ticker, rank=1, n_ranked=500,
                             is_pick=True, in_watchlist=False, price=1.0, actual_return=result,
                             index_return=None if result is None else 0.02))
    repo = BriefRepository(db)
    for _ in range(2):                       # a second brief for the same prices replaces the first
        repo.save(AiBriefORM(bar_at=day, generated_at=day, model="m", inputs="i", body=_brief().model_dump_json()))
    assert db.query(AiBriefORM).count() == 1
    record, = live_record(repo.results())
    assert record["n"] == 2 and record["briefs"] == 1
    assert record["happened"] == 0.5         # B's lead is smaller than the trading cost
    assert record["said"] == pytest.approx(0.48)
    assert live_record([]) == []
