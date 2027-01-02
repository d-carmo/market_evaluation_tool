"""Let the AI analyst practise on the past with a sliding window, and score it.

At each step the AI sees only what was known at the end of a window, makes its calls, and is then
compared with what happened right after. After every batch it studies its own results and writes
lessons, which it gets for the next, later batch; so no call is ever made with lessons from its future.
Each of those later windows is also analysed without lessons. Sensible-sounding lessons need not help, so
the live brief only gets them if they made the calls better here.

A model may simply remember how 2023 ended. Windows therefore carry no dates, company names, prices
or headlines, only the relative numbers. That makes remembering hard, though not provably impossible.
News can only be judged on live briefs.
"""
from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from ai.client import ask, model_name
from config import AppConfig
from data.exceptions import MLError
from prediction.ranking import N_PICKS, TRADING_COST, holding_returns, walk_forward
from prediction.reasons import describe

logger = logging.getLogger(__name__)

REPLAY_FILE = "ai_replay.json"
WINDOWS_FILE = "ai_windows.json"
YEARS = 5
STEP = 22                  # trading days between windows: just over 30 days, so results never overlap
BATCH = 12                 # windows between two rounds of lessons
CHOICES = 5
_WORKERS = 4
_ORIGIN = pd.Timestamp("2016-01-04")

SYSTEM = f"""You are a careful market analyst being tested on past market situations. For each holding \
period you get {N_PICKS} stocks that a statistical ranking picked out of the S&P 500, best ranked first. \
Names and dates are hidden; do not try to guess them.

For each period:
- choose exactly {CHOICES} different stocks from that period's list that are most likely to beat an S&P 500 \
index fund;
- give the chance, from 1 to 99, that each beats the fund. Historically a little under half of such stocks \
do, so stray far from 50 only with good reason;
- give the chance that the fund itself gains;
- say whether you would rather hold your stocks or the fund.
Lessons from earlier rounds are rules of thumb from few cases: weigh them, do not obey them."""

LESSONS_SYSTEM = """You are a market analyst reviewing your own past calls against what happened right after. \
Write at most 8 short, general lessons that would improve future calls: which situations and kinds of stock \
beat or trailed an index fund, and where your stated chances were off. Keep, correct or drop the earlier \
lessons in the light of the new cases. Returns are noisy and cases few: prefer rules that hold in several \
windows over explanations of one. Say how many of the cases you were shown support each lesson. Write for \
a reader without financial training, and do not mention window or stock numbers."""


class Choice(BaseModel):
    stock: str
    chance_beat_index: int = Field(ge=1, le=99)
    why: str = Field(description="one short sentence")


class PeriodCall(BaseModel):
    days: int
    chance_index_up: int = Field(ge=1, le=99)
    prefer: Literal["stocks", "index"]
    choices: list[Choice]


class WindowCall(BaseModel):
    reading: str = Field(description="two sentences on the state of the market")
    periods: list[PeriodCall]


class Lesson(BaseModel):
    lesson: str
    support: str = Field(description="e.g. 'held in 8 of 12 windows'")


class Lessons(BaseModel):
    lessons: list[Lesson] = Field(max_length=8)


# ── Windows ───────────────────────────────────────────────────────────────────

def build_windows(panel: pd.DataFrame, fund: pd.DataFrame, sectors: dict[str, str],
                  returns: dict[int, pd.Series]) -> list[dict]:
    """Past situations with the outcome of every candidate, oldest first.

    `returns` holds each horizon's forward returns. Candidates come from models trained only on earlier years.
    """
    scored = {h: walk_forward(panel, r, h) for h, r in returns.items()}
    index = {h: holding_returns(fund, h) for h in returns}
    closes = pd.Series(fund["close"].to_numpy(), index=next(iter(index.values())).index)
    usable = sorted(set.intersection(*(set(scored[h]["date"]) & set(index[h].dropna().index) for h in returns)))
    # Counted from a fixed day, so that later runs add windows instead of moving them
    counted = closes.index[closes.index >= _ORIGIN][::STEP]
    days = [d for d in counted if d in set(usable) and d >= usable[-1] - pd.DateOffset(years=YEARS)]
    if len(days) < 2 * BATCH:
        raise MLError("not enough history for the sliding window")
    known = panel[panel["date"].isin(days)].set_index(["date", "ticker"])
    out = []
    for day in days:
        names: dict[str, str] = {}
        periods = []
        for horizon, rows in scored.items():
            top = rows[rows["date"] == day].nlargest(N_PICKS, "score")
            facts = describe(known.loc[day].loc[top["ticker"]])
            stocks = []
            for row, texts in zip(top.itertuples(), facts):
                name = names.setdefault(row.ticker, f"S{len(names) + 1}")
                stocks.append({"stock": name, "ticker": row.ticker, "sector": sectors.get(row.ticker, "Unknown"),
                               "facts": texts, "result": float(row.ret)})
            periods.append({"days": horizon, "index_result": float(index[horizon][day]), "stocks": stocks})
        out.append({"date": str(day.date()), "market": _market(closes[:day], known.loc[day]), "periods": periods})
    return out


def _market(closes: pd.Series, rows: pd.DataFrame) -> dict[str, str]:
    """The state of the market at the end of a window, in relative numbers only."""
    def change(days: int) -> str:
        return f"{(closes.iloc[-1] / closes.iloc[-1 - days] - 1) * 100:+.1f}%"
    return {
        "index fund, past week": change(5), "past month": change(21), "past 3 months": change(63),
        "past year": change(250),
        "against its 200-day average": f"{(closes.iloc[-1] / closes.tail(200).mean() - 1) * 100:+.1f}%",
        "below its one-year high by": f"{(1 - closes.iloc[-1] / closes.tail(250).max()) * 100:.1f}%",
        "typical daily move, past month": f"{closes.pct_change().tail(21).std() * 100:.1f}%",
        "stocks above their own 200-day average": f"{(rows['dist_200'] > 0).mean() * 100:.0f}%",
        "typical stock, past month": f"{rows['r20'].median() * 100:+.1f}%",
    }


def _prompt(window: dict, lessons: list[dict]) -> str:
    shown = {"market": window["market"], "periods": [
        {"days": p["days"], "stocks": [{k: s[k] for k in ("stock", "sector", "facts")} for s in p["stocks"]]}
        for p in window["periods"]]}
    learned = "\n".join(f"- {item['lesson']} ({item['support']})" for item in lessons) or "None yet."
    return f"Lessons from earlier rounds:\n{learned}\n\nThe situation now:\n{json.dumps(shown, indent=1)}"


def _call_problems(window: dict, call: WindowCall) -> list[str]:
    lists = {p["days"]: {s["stock"] for s in p["stocks"]} for p in window["periods"]}
    if sorted(p.days for p in call.periods) != sorted(lists):
        return [f"give exactly one answer for each of these periods: {sorted(lists)}"]
    found = []
    for p in call.periods:
        chosen = [c.stock for c in p.choices]
        if len(set(chosen)) != CHOICES or len(chosen) != CHOICES:
            found.append(f"{p.days} days: choose exactly {CHOICES} different stocks")
        unknown = set(chosen) - lists[p.days]
        if unknown:
            found.append(f"{p.days} days: not in that period's list: {sorted(unknown)}")
    return found


def _compare(window: dict, call: WindowCall) -> list[dict]:
    """The call next to what happened just after the window."""
    out = []
    for p in window["periods"]:
        mine = next(c for c in call.periods if c.days == p["days"])
        stocks = {s["stock"]: s for s in p["stocks"]}
        out.append({
            "days": p["days"], "index": p["index_result"], "prefer": mine.prefer,
            "chance_index_up": mine.chance_index_up / 100,
            "ranking": float(np.mean([s["result"] for s in p["stocks"]])),
            "choices": [{"stock": c.stock, "chance": c.chance_beat_index / 100, "why": c.why,
                         "result": stocks[c.stock]["result"]} for c in mine.choices],
        })
    return out


# ── Running ───────────────────────────────────────────────────────────────────

def run(config: AppConfig, windows: list[dict], path: Path, say=logger.info) -> dict:
    """Work through the windows that have no calls yet. Progress is saved, so it can be stopped and resumed."""
    state = json.loads(path.read_text()) if path.exists() else {"model": model_name(config), "done": [], "rounds": []}
    done = {d["date"] for d in state["done"]}
    todo = [w for w in windows if w["date"] not in done and w["date"] > max(
        (r["until"] for r in state["rounds"]), default="")]
    while todo:
        # Finish a batch that was interrupted before starting a new one
        last = state["rounds"][-1]["until"] if state["rounds"] else ""
        open_calls = [d for d in state["done"] if d["date"] > last]
        batch = todo[:BATCH - len(open_calls)]
        lessons = state["rounds"][-1]["lessons"] if state["rounds"] else []

        def analyse(window: dict) -> dict:
            def call(known: list[dict]) -> WindowCall:
                return ask(config, SYSTEM, _prompt(window, known), WindowCall, lambda c: _call_problems(window, c))
            mine = call(lessons)
            return {"date": window["date"], "market": window["market"], "reading": mine.reading,
                    "periods": _compare(window, mine),
                    "without_lessons": _compare(window, call([])) if lessons else None}

        with ThreadPoolExecutor(_WORKERS) as pool:
            for result in pool.map(analyse, batch):
                state["done"].append(result)
                _save(path, state)
        todo = todo[len(batch):]
        open_calls = [d for d in state["done"] if d["date"] > last]
        if len(open_calls) < BATCH:
            break                                # too few new cases to learn from yet
        state["rounds"].append({"until": open_calls[-1]["date"],
                                "lessons": _learn(config, open_calls, lessons)})
        _save(path, state)
        say(f"Studied {len(state['done'])} of {len(windows)} windows, up to {open_calls[-1]['date']}")
    return state


def _learn(config: AppConfig, calls: list[dict], lessons: list[dict]) -> list[dict]:
    def pct(x: float) -> str:
        return f"{x * 100:+.1f}%"
    cases = [{"market": c["market"], "periods": [
        {"days": p["days"], "index fund made": pct(p["index"]), "you said chance fund gains": p["chance_index_up"],
         "all 20 ranked stocks made": pct(p["ranking"]),
         "your choices": [{"why": s["why"], "chance to beat fund": s["chance"], "made": pct(s["result"])}
                          for s in p["choices"]]} for p in c["periods"]]} for c in calls]
    answer = ask(config, LESSONS_SYSTEM, f"Earlier lessons:\n{json.dumps(lessons, indent=1)}\n\n"
                 f"New cases ({len(cases)} windows):\n{json.dumps(cases, indent=1)}", Lessons)
    return [item.model_dump() for item in answer.lessons]


def _save(path: Path, state: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state, allow_nan=False))
    os.replace(temp, path)


# ── Results ───────────────────────────────────────────────────────────────────

def load(config: AppConfig) -> dict | None:
    """Saved lessons and scores, or None before the first run."""
    path = Path(config.model_dir) / REPLAY_FILE
    if not path.exists():
        return None
    state = json.loads(path.read_text())
    if not state["done"]:
        return None
    done = state["done"]
    both = [d for d in done if d["without_lessons"]]
    effect = _lessons_effect(both) if both else None
    used = bool(effect and effect["used"])
    # Scores are for the way the live brief works
    shown = [d["periods"] if used else d["without_lessons"] or d["periods"] for d in done]
    return {"model": state["model"], "windows": len(done), "first": done[0]["date"], "last": done[-1]["date"],
            "lessons": state["rounds"][-1]["lessons"] if state["rounds"] else [], "lessons_effect": effect,
            "scores": scores(shown)}


def _lessons_effect(done: list[dict]) -> dict:
    """The same windows with and without lessons. They are used if both the picks and the chances got better."""
    having, lacking = scores([d["periods"] for d in done]), scores([d["without_lessons"] for d in done])
    return {"windows": len(done),
            "periods": [{"days": a["days"], "lead_with": a["lead"], "lead_without": b["lead"]}
                        for a, b in zip(having, lacking)],
            "used": all(sum(better(a, b) for a, b in zip(having, lacking)) > 0 for better in (
                lambda a, b: a["lead"] - b["lead"], lambda a, b: b["error"] - a["error"]))}


def scores(calls: list[list[dict]]) -> list[dict]:
    """Per holding period: the AI's choices against the index fund and against all ranked stocks, after costs."""
    out = []
    for days in sorted({p["days"] for periods in calls for p in periods}):
        rows = [p for periods in calls for p in periods if p["days"] == days]
        index = np.array([p["index"] for p in rows])
        mine = np.array([np.mean([c["result"] for c in p["choices"]]) for p in rows]) - TRADING_COST
        ranking = np.array([p["ranking"] for p in rows]) - TRADING_COST
        followed = np.where([p["prefer"] == "stocks" for p in rows], mine, index)
        chance = np.array([c["chance"] for p in rows for c in p["choices"]])
        beat = np.array([c["result"] - TRADING_COST > p["index"] for p in rows for c in p["choices"]])
        up = np.array([p["chance_index_up"] for p in rows])
        low, high = _range(mine - index)
        pick_low, pick_high = _range(mine - ranking)
        out.append({
            "days": days, "windows": len(rows),
            "gain": float((mine > 0).mean()), "index_gain": float((index > 0).mean()),
            "beat": float((mine > index).mean()), "ranking_beat": float((ranking > index).mean()),
            "average": float(mine.mean()), "index_average": float(index.mean()),
            "ranking_average": float(ranking.mean()), "followed_average": float(followed.mean()),
            "lead": float((mine - index).mean()), "lead_low": low, "lead_high": high,
            "over_ranking": float((mine - ranking).mean()), "over_ranking_low": pick_low,
            "over_ranking_high": pick_high,
            "said": float(chance.mean()), "happened": float(beat.mean()),
            # Mean squared error of the stated chances; below the second number they beat always saying the average
            "error": float(((chance - beat) ** 2).mean()), "error_flat": float(beat.mean() * (1 - beat.mean())),
            "index_error": float(((up - (index > 0)) ** 2).mean()),
            "index_error_flat": float((index > 0).mean() * (index <= 0).mean()),
            "proven": low > 0,
        })
    return out


def _range(values: np.ndarray) -> tuple[float, float]:
    """95% range of the mean. Windows do not overlap, so they can be redrawn one by one."""
    draw = np.random.default_rng(0).integers(0, len(values), (5000, len(values)))
    means = values[draw].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summary_for_prompt(report: dict | None) -> dict | None:
    """What the live analyst is told about its own practice."""
    if report is None:
        return None
    effect = report["lessons_effect"]
    learned = {"lessons (rules of thumb, not proven)": report["lessons"]} if effect and effect["used"] else {}
    return {**learned, "your record in practice": [
        f"{s['days']} days: your stocks beat the fund in {s['beat'] * 100:.0f}% of {s['windows']} windows; "
        f"you said {s['said'] * 100:.0f}% per stock on average and {s['happened'] * 100:.0f}% did; "
        f"average lead {s['lead'] * 100:+.2f} points" for s in report["scores"]]}



