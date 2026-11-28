"""BiLSTM short-term (1-6h) multi-pollutant forecasting package."""
from src.models.bilstm.evaluation import (
    compute_regression_metrics,
    evaluate_multihorizon_predictions,
    evaluate_rolling_origin,
)
from src.models.bilstm.model import BiLSTMConfig, BiLSTMForecasterNet
from src.models.bilstm.predict import (
    BiLSTMBundle,
    load_bilstm_bundle,
    predict_bilstm_batch,
    predict_bilstm_station,
)
from src.models.bilstm.train import (
    BiLSTMTrainConfig,
    StationWindowDataset,
    train_bilstm,
)

__all__ = [
    "BiLSTMBundle",
    "BiLSTMConfig",
    "BiLSTMForecasterNet",
    "BiLSTMTrainConfig",
    "StationWindowDataset",
    "compute_regression_metrics",
    "evaluate_multihorizon_predictions",
    "evaluate_rolling_origin",
    "load_bilstm_bundle",
    "predict_bilstm_batch",
    "predict_bilstm_station",
    "train_bilstm",
]
