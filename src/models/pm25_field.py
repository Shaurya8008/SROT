"""Model A: ward-level PM2.5 field estimator.

``PM25FieldModel`` wraps the LightGBM point + quantile models and the spatially
blocked cross-validation helpers behind a small, reusable interface.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.cv import blocked_cv_scores, summarize_cv
from src.models.model_a import (
    _HAS_LGB,
    DEFAULT_FEATURES,
    predict_model_a,
    train_model_a,
    train_quantile_model_a,
)


@dataclass
class PM25FieldModel:
    """LightGBM PM2.5 field model with optional quantile interval.

    Example
    -------
    >>> model = PM25FieldModel().fit(train_df)
    >>> preds = model.predict(test_df)
    >>> band = model.predict_interval(test_df)
    """

    feature_cols: list[str] = field(default_factory=lambda: list(DEFAULT_FEATURES))
    params: dict[str, Any] = field(default_factory=dict)
    seed: int = 42
    quantiles: tuple[float, float] = (0.1, 0.9)
    target_col: str = "pm25"
    model: Any = None
    lower_model: Any = None
    upper_model: Any = None

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame, target_col: str = "pm25") -> PM25FieldModel:
        """Fit the point model and the two quantile models."""
        if not _HAS_LGB:
            raise RuntimeError("lightgbm is not installed. pip install -r requirements.txt")
        self.target_col = target_col
        self.model = train_model_a(df, target_col=target_col, feature_cols=self.feature_cols,
                                   params=self.params, seed=self.seed)
        lo_q, hi_q = self.quantiles
        self.lower_model = train_quantile_model_a(df, lo_q, target_col=target_col,
                                                  feature_cols=self.feature_cols, seed=self.seed, params=self.params)
        self.upper_model = train_quantile_model_a(df, hi_q, target_col=target_col,
                                                  feature_cols=self.feature_cols, seed=self.seed, params=self.params)
        return self

    # -------------------------------------------------------------- predict
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Point prediction of PM2.5."""
        if self.model is None:
            raise RuntimeError("PM25FieldModel is not fitted yet.")
        return predict_model_a(self.model, df)

    def predict_interval(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return ``pm25``, ``lo`` and ``hi`` columns for the given rows."""
        if self.lower_model is None or self.upper_model is None:
            raise RuntimeError("PM25FieldModel is not fitted yet.")
        pm25 = self.predict(df)
        lo = predict_model_a(self.lower_model, df)
        hi = predict_model_a(self.upper_model, df)
        # quantile models can cross; enforce ordering
        lo = np.minimum(lo, pm25)
        hi = np.maximum(hi, pm25)
        return pd.DataFrame({"pm25": pm25, "lo": lo, "hi": hi}, index=df.index)

    # ------------------------------------------------------------------ CV
    def blocked_cv(
        self,
        df: pd.DataFrame,
        group_col: str = "station_id",
        target_col: str = "pm25",
    ) -> dict[str, float]:
        """Spatially blocked CV (leave-one-group-out) and summary metrics."""
        if not _HAS_LGB:
            raise RuntimeError("lightgbm is not installed. pip install -r requirements.txt")

        def _fit(train: pd.DataFrame):
            return train_model_a(train, target_col=target_col,
                                 feature_cols=self.feature_cols, params=self.params, seed=self.seed)

        folds = blocked_cv_scores(df, group_col, _fit, predict_model_a, target_col=target_col)
        return summarize_cv(folds)

    # -------------------------------------------------------------- persist
    def save(self, path: str | Path) -> Path:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> PM25FieldModel:
        import joblib

        return joblib.load(path)


__all__ = ["PM25FieldModel"]
