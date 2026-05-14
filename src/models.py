"""Neural network models for ECG heartbeat arrhythmia classification."""

from __future__ import annotations

import torch
from torch import nn

from src.dataset import NUM_CLASSES, SIGNAL_LENGTH


class ECGCNN(nn.Module):
    """Custom 1D CNN for ECG signals shaped as [batch, 1, 180]."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.35) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"ECGCNN expects input shaped as [batch, 1, {SIGNAL_LENGTH}].")
        x = self.features(x)
        return self.classifier(x)


class ECGMLP(nn.Module):
    """Simple multilayer perceptron baseline for flattened ECG signals."""

    def __init__(
        self,
        input_dim: int = SIGNAL_LENGTH,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def build_model(model_name: str, num_classes: int = NUM_CLASSES) -> nn.Module:
    """Factory used by training, evaluation, and the dashboard."""

    model_name = model_name.lower()
    if model_name == "cnn":
        return ECGCNN(num_classes=num_classes)
    if model_name == "mlp":
        return ECGMLP(num_classes=num_classes)
    raise ValueError(f"Unknown model name: {model_name}. Choose 'cnn' or 'mlp'.")
