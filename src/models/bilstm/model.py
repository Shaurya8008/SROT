"""PyTorch Bidirectional LSTM architecture for 1-6 hour multi-pollutant forecasting."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class BiLSTMConfig:
    """Serializable architecture hyperparameters for BiLSTMForecasterNet."""

    input_size: int
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    horizon: int = 6
    num_targets: int = 4
    lookback_hours: int = 48

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> BiLSTMConfig:
        return cls(**data)


class BiLSTMForecasterNet(nn.Module):
    """Two-layer Bidirectional LSTM predicting (batch_size, 6, 4) raw pollutant targets."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        horizon: int = 6,
        num_targets: int = 4,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.horizon = horizon
        self.num_targets = num_targets

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        # Combine last hidden state and temporal mean pooling over the 48h window.
        feat_dim = hidden_size * 4
        self.norm = nn.LayerNorm(feat_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, horizon * num_targets),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: ``x`` shape ``(batch, seq_len, input_size)`` -> ``(batch, horizon, num_targets)``."""
        seq_out, _ = self.lstm(x)
        last_step = seq_out[:, -1, :]
        mean_pool = seq_out.mean(dim=1)
        combined = self.norm(torch.cat([last_step, mean_pool], dim=-1))
        out = self.head(combined)
        return out.view(x.size(0), self.horizon, self.num_targets)


__all__ = ["BiLSTMConfig", "BiLSTMForecasterNet"]
