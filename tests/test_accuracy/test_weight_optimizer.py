"""Tests for accuracy/weight_optimizer.py."""
from __future__ import annotations

import pytest

from accuracy.weight_optimizer import (
    DEFAULT_BLEND,
    compute_blend_weights,
    compute_signal_weights,
)

DEFAULTS = {"rsi": 1.0, "macd": 1.5, "trend": 2.0, "volume": 0.8, "bb": 1.0, "stoch": 0.8,
            "sentiment": 0.5}


# ── compute_signal_weights ────────────────────────────────────────────────────

def _signals(right, wrong, name="rsi"):
    return [({name: 1}, "UP")] * right + [({name: 1}, "DOWN")] * wrong


class TestComputeSignalWeights:

    def test_defaults_without_enough_votes(self):
        assert compute_signal_weights(DEFAULTS, []) == DEFAULTS
        assert compute_signal_weights(DEFAULTS, _signals(9, 0)) == DEFAULTS

    def test_half_right_keeps_default(self):
        assert compute_signal_weights(DEFAULTS, _signals(50, 50)) == DEFAULTS

    def test_accuracy_moves_only_that_weight(self):
        better = compute_signal_weights(DEFAULTS, _signals(60, 40, "ma_cross"))
        worse = compute_signal_weights(DEFAULTS, _signals(40, 60, "ma_cross"))
        assert better == {**DEFAULTS, "trend": pytest.approx(2.2)}
        assert worse == {**DEFAULTS, "trend": pytest.approx(1.8)}

    def test_more_evidence_moves_weights_further(self):
        few = compute_signal_weights(DEFAULTS, _signals(12, 8))["rsi"]
        many = compute_signal_weights(DEFAULTS, _signals(240, 160))["rsi"]
        assert 1.0 < few < many < 1.2

    def test_weights_stay_positive_and_below_double(self):
        assert compute_signal_weights(DEFAULTS, _signals(0, 100_000))["rsi"] == 0.05
        assert compute_signal_weights(DEFAULTS, _signals(100_000, 0))["rsi"] <= 2.0

    def test_neutral_flat_and_unknown_votes_are_skipped(self):
        votes = [({"rsi": 0}, "UP"), ({"rsi": 1}, "FLAT"), ({"other": 1}, "UP")] * 50
        assert compute_signal_weights(DEFAULTS, votes) == DEFAULTS


# ── compute_blend_weights ─────────────────────────────────────────────────────

def _votes(n, xgb, lstm, rf):
    """n forecasts of an UP move; each model is right in its first `xgb`/`lstm`/`rf` ones."""
    return [tuple(None if k is None else "UP" if i < k else "DOWN" for k in (xgb, lstm, rf)) + ("UP",)
            for i in range(n)]


class TestComputeBlendWeights:

    def test_none_when_too_few_votes(self):
        assert compute_blend_weights(_votes(9, 9, 0, 0)) is None

    def test_none_with_a_single_model(self):
        assert compute_blend_weights(_votes(50, 40, None, None)) is None

    def test_none_when_every_model_is_always_wrong(self):
        assert compute_blend_weights(_votes(50, 0, 0, 0)) is None

    def test_equal_accuracy_keeps_defaults(self):
        assert compute_blend_weights(_votes(200, 90, 90, 90)) == pytest.approx(DEFAULT_BLEND)

    def test_better_model_gains_and_weights_sum_to_one(self):
        xgb, lstm, rf = compute_blend_weights(_votes(100, 40, 60, 40))
        assert lstm > 0.25 and xgb < 0.50 and rf < 0.25
        assert xgb + lstm + rf == pytest.approx(1.0, abs=1e-3)

    def test_more_evidence_moves_weights_further(self):
        few = compute_blend_weights(_votes(20, 8, 12, 8))
        many = compute_blend_weights(_votes(200, 80, 120, 80))
        assert many[1] > few[1] > 0.25

    def test_missing_model_keeps_its_default_share(self):
        xgb, lstm, rf = compute_blend_weights(_votes(100, 40, 60, None))
        assert rf == 0.25 and lstm > 0.25
        assert xgb + lstm == pytest.approx(0.75, abs=1e-3)

    def test_models_are_compared_on_the_same_forecasts(self):
        # The LSTM's extra easy wins, where the others have no vote, must not count.
        alone = [(None, "UP", None, "UP")] * 100
        shared = _votes(50, 20, 20, 20)
        assert compute_blend_weights(shared + alone) == compute_blend_weights(shared)
