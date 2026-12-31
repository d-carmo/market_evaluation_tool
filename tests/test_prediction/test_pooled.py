"""Shared model: features, validation, persistence, prediction and gating."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from data.models import EnrichedData, PriceForecast, PredictionResult
from prediction.pooled import NO_SIGNALS, PooledTrainer, update_pooled
from prediction.pooled_features import (
    GROUP_FEATURES, POOLED_FEATURES, asset_group, bitcoin_features, build_panel, latest_features, recent_context,
)
from prediction.validation import apply_temperature, fit_temperature, purged_holdout
from tests.test_analysis.conftest import make_enriched

_TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


def _ticker(name: str, seed: int, market: str = "stock", n: int = 500) -> EnrichedData:
    data = make_enriched(n=n, ticker=name)
    close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.02, n)))
    df = data.df.assign(close=close, open=close, high=close * 1.01, low=close * 0.99)
    return replace(data, df=df, market_type=market)


@pytest.fixture(scope="module")
def universe() -> dict[str, EnrichedData]:
    data = {t: _ticker(t, i) for i, t in enumerate(_TICKERS)}
    for i, t in enumerate(["BTC-USD", "X-USD", "Y-USD", "Z-USD", "W-USD", "V-USD"]):
        data[t] = _ticker(t, 50 + i, "crypto")
    return data


@pytest.fixture(scope="module")
def trained(universe, tmp_path_factory):
    path = tmp_path_factory.mktemp("models")
    ready = update_pooled(universe, path, [3, 7], 0.005, 7)
    assert ready == {(g, h): True for g in ("stock", "crypto") for h in (3, 7)}
    return path


def _score(data):
    from analysis import analyze
    from config import SignalWeights
    return analyze(data, SignalWeights())


@pytest.mark.parametrize("ticker", ["CCC", "X-USD", "BTC-USD"])
def test_live_features_match_training_features(universe, ticker):
    panel = build_panel(universe)
    live = latest_features(universe[ticker], recent_context(panel))
    row = panel[panel["ticker"] == ticker].iloc[-1:][
        GROUP_FEATURES[asset_group(universe[ticker].market_type)]].to_numpy(dtype=float)
    np.testing.assert_allclose(live, row, rtol=1e-9)


def test_features_do_not_look_ahead(universe):
    full = build_panel(universe)
    cut = full["date"].max() - pd.Timedelta(days=30)
    past = build_panel({t: replace(d, df=d.df[d.df.index.tz_localize(None) <= cut])
                        for t, d in universe.items()})
    expected = full[full["date"] <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(past[GROUP_FEATURES["crypto"]], expected[GROUP_FEATURES["crypto"]])


def test_stale_context_is_rejected(universe):
    context = recent_context(build_panel(universe))
    context["date"] -= pd.Timedelta(days=60)
    assert latest_features(universe["AAA"], context) is None


def test_holdout_is_later_and_purged():
    dates = pd.date_range("2024-01-01", periods=200)
    fit, hold = purged_holdout(dates, horizon=7)
    assert dates[hold].min() - dates[fit].max() > pd.Timedelta(days=7)
    assert dates[hold].max() == dates.max()


def test_temperature_softens_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 600)
    proba = np.full((600, 3), 0.025)
    proba[np.arange(600), np.where(rng.random(600) < 0.5, y, (y + 1) % 3)] = 0.95
    t = fit_temperature(proba, y)
    scaled = apply_temperature(proba, t)
    assert t > 1 and scaled.max() < 0.6
    np.testing.assert_array_equal(scaled.argmax(1), proba.argmax(1))


def test_round_trip_and_tamper_check(universe, trained):
    trainer = PooledTrainer(trained, 3)
    model = trainer.load()
    assert model.report.holdout_n > 0
    X = build_panel(universe)[POOLED_FEATURES].to_numpy(dtype=float)[-5:]
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1.0, rtol=1e-6)

    original = trainer.model_path.read_bytes()
    try:
        trainer.model_path.write_bytes(original + b" ")
        assert trainer.load() is None
    finally:
        trainer.model_path.write_bytes(original)


def test_recent_model_is_not_retrained(universe, trained):
    before = PooledTrainer(trained, 3).load().report.trained_at
    update_pooled(universe, trained, [3], 0.005, 7)
    assert PooledTrainer(trained, 3).load().report.trained_at == before


def test_predictor_uses_shared_model(universe, trained):
    from prediction import get_predictor
    data = universe["AAA"]
    result = get_predictor("pooled", trained).predict(data, _score(data), [3, 7])
    assert result.model == "pooled"
    assert (result.short_forecast.horizon_days, result.long_forecast.horizon_days) == (3, 7)
    assert result.short_forecast.high_confidence in (True, False)


def test_predictor_falls_back_without_model(universe, tmp_path):
    from prediction import get_predictor
    data = universe["AAA"]
    assert get_predictor("pooled", tmp_path).predict(data, _score(data), [3, 7]).model == "statistical"


@pytest.mark.parametrize("short, long, expected", [
    (("UP", True), ("UP", True), "BUY"),
    (("UP", False), ("DOWN", True), "SELL"),
    (("UP", True), ("DOWN", True), "HOLD"),
    (("UP", False), ("UP", False), "HOLD"),
    (("FLAT", True), ("FLAT", True), "HOLD"),
    (("UP", None), ("UP", None), "BUY"),      # no validated level: rule-based action kept
])
def test_confidence_gate(universe, short, long, expected):
    from prediction.pooled_predictor import apply_confidence_gate
    forecasts = [PriceForecast(h, 1, 2, 3, d, 0.6, c) for h, (d, c) in ((3, short), (7, long))]
    score = replace(_score(universe["AAA"]), action="BUY")
    assert apply_confidence_gate(score, PredictionResult("AAA", 2, *forecasts, "m")).action == expected


def test_closed_gate_is_unreachable():
    assert NO_SIGNALS > 1.0


def test_gate_needs_a_clear_edge():
    from prediction.pooled import beats_baseline
    dates = pd.DatetimeIndex(np.repeat(pd.date_range("2024-01-01", periods=20, freq="7D").values, 10))
    baseline = np.tile([1, 0], 100)
    assert beats_baseline(np.tile([1, 1, 1, 0], 50), baseline, dates)
    assert not beats_baseline(baseline, baseline, dates)
    # One lucky week and one slightly bad one is not an edge
    one_week = baseline.copy()
    one_week[:10] = 1
    one_week[10] = 0
    assert not beats_baseline(one_week, baseline, dates)


def test_gate_stays_closed_for_only_following_a_falling_market(tmp_path):
    falling = {}
    for i, t in enumerate(["BTC-USD", "X-USD", "Y-USD", "Z-USD", "W-USD", "V-USD"]):
        data = _ticker(t, i, "crypto")
        fall = np.exp(-0.01 * np.arange(len(data.df)))
        falling[t] = replace(data, df=data.df.assign(
            **{c: data.df[c] * fall for c in ("open", "high", "low", "close")}))
    report = PooledTrainer(tmp_path, 7, group="crypto").train(build_panel(falling)).report
    assert report.signal_accuracy > report.signal_always_up + 0.3     # looks brilliant
    assert report.min_confidence == NO_SIGNALS


def test_crypto_and_stock_use_their_own_model(universe, trained):
    stock = PooledTrainer(trained, 3, group="stock").load()
    crypto = PooledTrainer(trained, 3, group="crypto").load()
    assert stock.classifier.n_features_in_ == len(POOLED_FEATURES)
    assert crypto.classifier.n_features_in_ == len(GROUP_FEATURES["crypto"])
    assert stock.report.n_rows + crypto.report.n_rows == 12 * (500 - 60 - 3)


def test_halving_clock_and_stock_isolation(universe):
    btc = bitcoin_features(universe["BTC-USD"]).set_index("date")
    assert btc.loc["2024-04-19", "btc_halving_days"] == 1439   # still the 2020 halving
    assert btc.loc["2024-04-20", "btc_halving_days"] == 0
    panel = build_panel(universe)
    assert panel.loc[panel["is_crypto"] == 0, "btc_r5"].isna().all()
    assert panel.loc[panel["is_crypto"] == 1, "btc_r5"].notna().all()


@pytest.mark.parametrize("crypto_method, groups, stock, crypto", [
    ("pooled", ("crypto",), "statistical", "pooled"),
    ("", (), "statistical", "statistical"),
])
def test_method_is_chosen_by_market_type(universe, tmp_path, crypto_method, groups, stock, crypto):
    from config import load_config
    from prediction import PredictorSet
    config = replace(load_config(), predictor_method="statistical", model_dir=str(tmp_path),
                     predictor_method_crypto=crypto_method, forecast_extended=0)
    assert config.pooled_groups == groups
    predictors = PredictorSet(config)
    predictors.prepare(universe)
    models = [predictors.predict(universe[t], _score(universe[t])).model for t in ("AAA", "X-USD")]
    assert models == [stock, crypto]
