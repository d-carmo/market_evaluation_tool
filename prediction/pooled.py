"""One XGBoost model per asset group (stock, crypto) and horizon, shared by its tickers.

Commodities belong to the stock group. Crypto adds Bitcoin features.

The most recent 20% of dates is held out: its first half picks the tree count, its
second half calibrates probabilities, measures accuracy and sets the confidence a
forecast needs before it counts as a signal. The saved model is refit on all rows.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from data.exceptions import MLError
from data.models import EnrichedData
from prediction.labels import forward_returns
from prediction.pooled_features import (
    GROUP_FEATURES, build_panel, latest_features, recent_context,
)
from prediction.trainer import _get_lock, _sha256
from prediction.validation import (
    apply_temperature, fit_temperature, purge_gap, purged_holdout,
)

logger = logging.getLogger(__name__)

_LOCK_KEY = "_pooled"
_CONTEXT_FILE = "_pooled_context.parquet"
_MIN_ROWS = 2000
_MIN_TICKERS = 5
_MAX_TREES = 500
_MIN_TREES = 20
_SIGNAL_SHARE = 0.20        # most confident share of forecasts eligible as signals
_MIN_SIGNAL_SAMPLES = 100
NO_SIGNALS = 2.0            # unreachable confidence: the gate stays closed

_PARAMS = dict(
    max_depth=3, learning_rate=0.03, subsample=0.6, colsample_bytree=0.5,
    min_child_weight=50, reg_lambda=20, tree_method="hist",
    objective="multi:softprob", num_class=3, eval_metric="mlogloss",
    random_state=42, verbosity=0,
)


@dataclass(frozen=True)
class PooledReport:
    """Holdout results and settings stored beside the model."""

    horizon: int
    threshold: float
    trained_at: str
    data_until: str
    n_rows: int
    n_trees: int
    temperature: float
    min_confidence: float
    holdout_from: str
    holdout_n: int
    holdout_accuracy: float
    holdout_always_up: float
    signal_n: int
    signal_accuracy: float
    signal_always_up: float


def direction_labels(returns: np.ndarray, threshold: float) -> np.ndarray:
    """DOWN=0, FLAT=1, UP=2."""
    return np.where(returns > threshold, 2, np.where(returns < -threshold, 0, 1))


def beats_baseline(
    correct: np.ndarray, baseline: np.ndarray, dates: pd.DatetimeIndex, horizon: int = 7
) -> bool:
    """True if the accuracy edge exceeds one standard error, clustered over time.

    Forecasts whose outcome windows overlap rise and fall together, so the independent
    unit is a week, or the horizon itself when that is longer.
    """
    if horizon > 7:
        periods = (dates - dates.min()).days // horizon
    else:
        periods = dates.to_period("W")
    gain = correct.astype(float) - baseline.astype(float)
    edge = gain.mean()
    totals = pd.Series(gain - edge).groupby(periods).sum()
    groups = len(totals)
    if groups < 2:
        return False
    variance = (totals ** 2).sum() * groups / (groups - 1)
    return bool(edge > np.sqrt(variance) / len(gain))


def add_forward_returns(panel: pd.DataFrame, horizon: int) -> pd.Series:
    """Forward return of every panel row, aligned to the panel's index."""
    parts = []
    for _, rows in panel.groupby("ticker", sort=False):
        rows = rows.sort_values("date")
        returns = forward_returns(
            pd.Series(rows["close"].to_numpy(), index=pd.DatetimeIndex(rows["date"])), horizon)
        parts.append(pd.Series(returns.to_numpy(), index=rows.index))
    return pd.concat(parts).reindex(panel.index)


class PooledModel:
    """A fitted classifier plus its holdout report."""

    def __init__(self, classifier, report: PooledReport) -> None:
        self.classifier = classifier
        self.report = report

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Calibrated [DOWN, FLAT, UP] probabilities, one row per input row."""
        return apply_temperature(self.classifier.predict_proba(X), self.report.temperature)


class PooledTrainer:
    """Trains, saves and loads one asset group's shared model for one horizon."""

    def __init__(
        self, model_dir: Path, horizon: int, label_threshold: float = 0.005, group: str = "stock"
    ) -> None:
        self.model_dir = Path(model_dir).resolve()
        self.horizon = horizon
        self.threshold = label_threshold
        self.group = group
        self.features = GROUP_FEATURES[group]
        self.model_path = self.model_dir / f"_pooled_{group}_{horizon}d.json"
        self.report_path = self.model_dir / f"_pooled_{group}_{horizon}d.meta.json"

    def train(self, panel: pd.DataFrame, returns: pd.Series | None = None) -> PooledModel:
        """Fit on this group's panel rows whose outcome is known. MLError if too few."""
        if returns is None:
            returns = add_forward_returns(panel, self.horizon) if len(panel) else pd.Series(dtype=float)
        known = returns.notna() & (panel["is_crypto"] == float(self.group == "crypto"))
        rows = panel[known]
        if len(rows) < _MIN_ROWS or rows["ticker"].nunique() < _MIN_TICKERS:
            raise MLError(
                f"pooled model needs {_MIN_ROWS} rows from {_MIN_TICKERS} tickers, "
                f"got {len(rows)} from {rows['ticker'].nunique()}")

        X = rows[self.features].to_numpy(dtype=float)
        y = direction_labels(returns[known].to_numpy(), self.threshold)
        dates = pd.DatetimeIndex(rows["date"])

        fit, hold = purged_holdout(dates, self.horizon)
        held_dates = np.sort(dates[hold].unique())
        middle = pd.Timestamp(held_dates[len(held_dates) // 2])
        stop = hold & np.asarray(dates < middle - purge_gap(self.horizon))
        check = hold & np.asarray(dates >= middle)
        if not stop.any() or len(np.unique(y[fit])) < 3:
            raise MLError("pooled model: not enough history for a holdout")

        probe = self._classifier(_MAX_TREES, early_stopping_rounds=30)
        probe.fit(X[fit], y[fit], eval_set=[(X[stop], y[stop])], verbose=False)
        n_trees = max(_MIN_TREES, probe.best_iteration + 1)

        raw = probe.predict_proba(X[check])
        temperature = fit_temperature(raw, y[check])
        proba = apply_temperature(raw, temperature)
        correct, up = proba.argmax(axis=1) == y[check], y[check] == 2
        confidence = proba.max(axis=1)
        cutoff = float(np.quantile(confidence, 1 - _SIGNAL_SHARE))
        top = confidence >= cutoff
        # Only open the gate if confident forecasts clearly beat both "always UP" and "always
        # DOWN" on the same rows; in a falling market, saying DOWN every time takes no skill.
        earns_signals = top.sum() >= _MIN_SIGNAL_SAMPLES and all(
            beats_baseline(correct[top], (y[check] == side)[top], dates[check][top], self.horizon)
            for side in (0, 2))

        final = self._classifier(n_trees)
        final.fit(X, y)
        return PooledModel(final, PooledReport(
            horizon=self.horizon,
            threshold=self.threshold,
            trained_at=datetime.now(timezone.utc).isoformat(),
            data_until=str(panel["date"].max().date()),
            n_rows=len(rows),
            n_trees=n_trees,
            temperature=temperature,
            min_confidence=cutoff if earns_signals else NO_SIGNALS,
            holdout_from=str(middle.date()),
            holdout_n=int(check.sum()),
            holdout_accuracy=float(correct.mean()),
            holdout_always_up=float(up.mean()),
            signal_n=int(top.sum()),
            signal_accuracy=float(correct[top].mean()),
            signal_always_up=float(up[top].mean()),
        ))

    def save(self, model: PooledModel) -> None:
        self.model_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        with _get_lock(_LOCK_KEY):
            temp = self.model_path.with_name(f"{self.model_path.stem}.tmp.json")
            model.classifier.save_model(str(temp))
            meta = {"sha256": _sha256(temp), "features": self.features, **asdict(model.report)}
            os.replace(temp, self.model_path)
            self.report_path.write_text(json.dumps(meta, indent=2))

    def load(self) -> PooledModel | None:
        """Saved model, or None if missing, altered, or built from other features."""
        if not (self.model_path.exists() and self.report_path.exists()):
            return None
        import xgboost as xgb
        with _get_lock(_LOCK_KEY):
            meta = json.loads(self.report_path.read_text())
            if meta.pop("sha256") != _sha256(self.model_path):
                logger.error("Pooled model integrity check failed for h=%dd", self.horizon)
                return None
            if meta.pop("features") != self.features:
                logger.warning("Pooled model h=%dd uses other features; retrain it", self.horizon)
                return None
            classifier = xgb.XGBClassifier()
            classifier.load_model(str(self.model_path))
        return PooledModel(classifier, PooledReport(**meta))

    def age_days(self) -> float:
        """Days since the saved model was trained (infinite if there is none)."""
        if not (self.model_path.exists() and self.report_path.exists()):
            return float("inf")
        trained = datetime.fromisoformat(json.loads(self.report_path.read_text())["trained_at"])
        return (datetime.now(timezone.utc) - trained).total_seconds() / 86400

    @staticmethod
    def _classifier(n_trees: int, **kwargs):
        try:
            import xgboost as xgb
        except ImportError as exc:
            raise MLError("xgboost is not installed") from exc
        return xgb.XGBClassifier(n_estimators=n_trees, **_PARAMS, **kwargs)


def update_pooled(
    enriched: dict[str, EnrichedData],
    model_dir: Path,
    horizons: list[int],
    label_threshold: float,
    max_age_days: float,
    groups: tuple[str, ...] = ("stock", "crypto"),
) -> dict[tuple[str, int], bool]:
    """Refresh the market context and retrain models older than `max_age_days`.

    Pass 0 to force training. Returns {(group, horizon): usable model exists}.
    """
    panel = build_panel(enriched)
    if panel.empty:
        return {(g, h): False for g in groups for h in horizons}
    save_context(model_dir, recent_context(panel))

    ready: dict[tuple[str, int], bool] = {}
    for group, h in [(g, h) for g in groups for h in horizons]:
        trainer = PooledTrainer(model_dir, h, label_threshold, group)
        if trainer.age_days() < max_age_days:
            ready[group, h] = True
            continue
        try:
            model = trainer.train(panel)
            trainer.save(model)
            ready[group, h] = True
            r = model.report
            logger.info(
                "Pooled %s model h=%dd: holdout %.1f%% vs always-UP %.1f%%; signals %.1f%% vs %.1f%% (%s)",
                group, h, r.holdout_accuracy * 100, r.holdout_always_up * 100,
                r.signal_accuracy * 100, r.signal_always_up * 100,
                "off" if r.min_confidence >= NO_SIGNALS else f"at {r.min_confidence:.0%}+",
            )
        except MLError as exc:
            logger.warning("Pooled training failed for %s h=%dd: %s", group, h, exc)
            ready[group, h] = False
    return ready


def save_context(model_dir: Path, context: pd.DataFrame) -> None:
    path = Path(model_dir).resolve() / _CONTEXT_FILE
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp = path.with_suffix(".tmp")
    context.to_parquet(temp)
    os.replace(temp, path)


def load_context(model_dir: Path) -> pd.DataFrame | None:
    path = Path(model_dir).resolve() / _CONTEXT_FILE
    return pd.read_parquet(path) if path.exists() else None


__all__ = [
    "NO_SIGNALS", "PooledModel", "PooledReport", "PooledTrainer", "add_forward_returns",
    "direction_labels", "latest_features", "load_context", "save_context", "update_pooled",
]
