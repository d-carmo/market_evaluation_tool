"""Time-ordered holdout and probability calibration shared by all trainers."""
from __future__ import annotations

import numpy as np
import pandas as pd

# A label can resolve a few days after date + horizon (weekend plus holidays).
_RESOLVE_BUFFER_DAYS = 5


def purge_gap(horizon: int) -> pd.Timedelta:
    """Gap needed so no training label overlaps the period that follows it."""
    return pd.Timedelta(days=horizon + _RESOLVE_BUFFER_DAYS)


def purged_holdout(
    dates: pd.DatetimeIndex, horizon: int, fraction: float = 0.2
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean (train, holdout) masks: the most recent `fraction` of dates is held out."""
    unique = np.sort(pd.unique(dates))
    cut = pd.Timestamp(unique[int(len(unique) * (1 - fraction))])
    return np.asarray(dates < cut - purge_gap(horizon)), np.asarray(dates >= cut)


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Soften (T > 1) or sharpen (T < 1) probabilities. Never changes the argmax."""
    logits = np.log(np.clip(proba, 1e-9, 1.0)) / temperature
    logits -= logits.max(axis=-1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / scaled.sum(axis=-1, keepdims=True)


def fit_temperature(proba: np.ndarray, y: np.ndarray) -> float:
    """Temperature minimising log loss on held-out predictions."""
    if len(y) == 0:
        return 1.0
    rows = np.arange(len(y))

    def log_loss(t: float) -> float:
        return -np.log(np.clip(apply_temperature(proba, t)[rows, y], 1e-9, 1.0)).mean()

    return float(min(np.geomspace(0.5, 20.0, 80), key=log_loss))
