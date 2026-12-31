from pathlib import Path

from prediction.base import AbstractPredictor
from prediction.ml import MLPredictor
from prediction.odds import with_chances
from prediction.ranges import with_usual_ranges
from prediction.statistical import StatisticalPredictor


def get_predictor(
    method: str = "ensemble",
    model_dir: Path | None = None,
    db=None,
) -> AbstractPredictor:
    """Return the appropriate predictor instance.

    Args:
        method:    "pooled" | "statistical" | "ml" | "lstm" | "ensemble" | "rf" | "rf_ensemble"
        model_dir: Directory where model files are stored.
        db:        Optional SQLAlchemy Session (used by ensemble for blend weights).

    Raises:
        ValueError: for unknown method names.
    """
    if method == "pooled":
        from prediction.pooled_predictor import PooledPredictor
        return PooledPredictor(model_dir=model_dir)
    if method == "statistical":
        return StatisticalPredictor()
    if method == "ml":
        return MLPredictor(model_dir=model_dir)
    if method == "lstm":
        from prediction.lstm_predictor import LSTMPredictor
        return LSTMPredictor(model_dir=model_dir)
    if method == "ensemble":
        from prediction.ensemble_predictor import EnsemblePredictor
        pred = EnsemblePredictor(model_dir=model_dir, include_rf=False)
        if db is not None:
            pred.set_db_session(db)
        return pred
    if method == "rf":
        from prediction.rf_predictor import RFPredictor
        return RFPredictor(model_dir=model_dir)
    if method == "rf_ensemble":
        from prediction.ensemble_predictor import EnsemblePredictor
        pred = EnsemblePredictor(model_dir=model_dir, include_rf=True)
        if db is not None:
            pred.set_db_session(db)
        return pred
    raise ValueError(
        f"Unknown predictor method: {method!r}. "
        "Choose 'pooled', 'statistical', 'ml', 'lstm', 'ensemble', 'rf', or 'rf_ensemble'."
    )


class PredictorSet:
    """Predicts each ticker with the method configured for its market type."""

    def __init__(self, config, db=None) -> None:
        self._config = config
        self._db = db
        self._predictors: dict[str, AbstractPredictor] = {}

    def prepare(self, enriched: dict, max_age_days: float | None = None) -> dict:
        """Refresh the shared models in use. Pass every ticker, whatever its method:
        they all feed the market features. Returns {(group, horizon): ready}."""
        config = self._config
        if not config.pooled_groups:
            return {}
        from prediction.pooled import update_pooled
        self._predictors.clear()
        return update_pooled(
            enriched, Path(config.model_dir), config.horizons, config.ml_label_threshold,
            config.pooled_retrain_days if max_age_days is None else max_age_days,
            config.pooled_groups)

    def predict(self, data, score):
        method = self._config.method_for(data.market_type)
        if method not in self._predictors:
            self._predictors[method] = get_predictor(
                method, Path(self._config.model_dir), db=self._db)
        result = self._predictors[method].predict(data, score, self._config.horizons)
        closes = data.df["close"]
        return with_chances(with_usual_ranges(result, closes, data.market_type), closes, data.market_type)
