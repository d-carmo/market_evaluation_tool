import json
from dataclasses import replace

import pytest

from ai import replay
from config import load_config


def _window(i, result=0.02):
    stocks = [{"stock": f"S{n}", "ticker": f"REAL{n}", "sector": "Tech", "facts": ["Up 5%"],
               "result": result if n <= 5 else -0.02} for n in range(1, 21)]
    return {"date": f"2024-{i // 28 + 1:02d}-{i % 28 + 1:02d}", "market": {"past week": "+1.0%"},
            "periods": [{"days": 7, "index_result": 0.01, "stocks": stocks}]}


@pytest.fixture
def asked(monkeypatch):
    prompts = []

    def ask(config, system, prompt, shape, problems=lambda a: []):
        prompts.append(prompt)
        if shape is replay.Lessons:
            return replay.Lessons(lessons=[{"lesson": f"lesson {prompt.count('index fund made')}", "support": "all"}])
        call = replay.WindowCall(reading="r", periods=[{
            "days": 7, "chance_index_up": 60, "prefer": "stocks",
            "choices": [{"stock": f"S{n}", "chance_beat_index": 55, "why": "w"} for n in range(1, 6)]}])
        assert problems(call) == []
        return call
    monkeypatch.setattr(replay, "ask", ask)
    return prompts


def test_windows_hide_names_dates_and_outcomes(asked, tmp_path):
    replay.run(load_config(), [_window(0)], tmp_path / "r.json")
    assert "S20" in asked[0]
    for secret in ("REAL", "2024", "0.02", "result"):
        assert secret not in asked[0]


def test_lessons_only_reach_later_windows_and_runs_resume(asked, tmp_path):
    windows, path = [_window(i) for i in range(30)], tmp_path / "r.json"
    replay.run(load_config(), windows[:20], path)
    first = asked[:12]
    assert all("None yet." in p for p in first)
    state = json.loads(path.read_text())
    assert len(state["done"]) == 20 and len(state["rounds"]) == 1
    assert [bool(d["without_lessons"]) for d in state["done"]] == [False] * 12 + [True] * 8
    assert sum("lesson 12" in p for p in asked) == 8

    asked.clear()
    state = replay.run(load_config(), windows, path)
    assert len(state["done"]) == 30 and len({d["date"] for d in state["done"]}) == 30
    assert len(state["rounds"]) == 2 and state["rounds"][1]["until"] == windows[23]["date"]
    assert len(asked) == 21                                  # 10 new windows, twice, and one round of lessons


def test_scores_compare_after_costs(asked, tmp_path):
    config = replace(load_config(), model_dir=str(tmp_path))
    replay.run(config, [_window(i) for i in range(12)], tmp_path / replay.REPLAY_FILE)
    report = replay.load(config)
    score, = report["scores"]
    assert score["average"] == pytest.approx(0.019) and score["lead"] == pytest.approx(0.009)
    assert score["ranking_average"] == pytest.approx(-0.011)
    assert score["happened"] == 1.0 and score["said"] == pytest.approx(0.55) and score["proven"]
    assert report["lessons"] and replay.load(replace(config, model_dir=str(tmp_path / "none"))) is None


def test_wrong_choices_are_reported():
    call = replay.WindowCall(reading="r", periods=[{"days": 7, "chance_index_up": 60, "prefer": "index", "choices": [
        {"stock": s, "chance_beat_index": 50, "why": "w"} for s in ("S1", "S1", "S2", "S3", "S99")]}])
    found = replay._call_problems(_window(0), call)
    assert any("5 different" in f for f in found) and any("S99" in f for f in found)


def _scored(result, chance):
    return [{"days": 7, "index": 0.0, "prefer": "stocks", "chance_index_up": 0.5, "ranking": 0.0,
             "choices": [{"stock": "S1", "chance": chance, "why": "w", "result": result}]}]


@pytest.mark.parametrize("gain, chance, used", [(0.03, 0.7, True), (0.01, 0.7, False), (0.03, 0.4, False)])
def test_lessons_reach_the_live_brief_only_if_they_helped(tmp_path, gain, chance, used):
    config = replace(load_config(), model_dir=str(tmp_path))
    done = [{"date": f"2024-01-{i:02d}", "periods": _scored(gain, chance), "without_lessons": _scored(0.02, 0.6)}
            for i in range(1, 5)]
    (tmp_path / replay.REPLAY_FILE).write_text(json.dumps(
        {"model": "m", "done": done, "rounds": [{"until": "2024-01-04", "lessons": [{"lesson": "L", "support": "s"}]}]}))
    report = replay.load(config)
    assert report["lessons_effect"]["used"] is used
    assert ("L" in json.dumps(replay.summary_for_prompt(report))) is used
    assert report["scores"][0]["average"] == pytest.approx((gain if used else 0.02) - 0.001)
