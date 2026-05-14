"""Dataset utilities for MIT-BIH heartbeat CSV files.

Expected CSV format:
    - Optional first column: Unnamed: 0.
    - Columns 0..179: ECG signal values.
    - Column target: integer class label in [0, 4].
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


SIGNAL_LENGTH = 180
NUM_CLASSES = 5
FEATURE_COLUMNS = [str(index) for index in range(SIGNAL_LENGTH)]
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SPLIT_RANDOM_STATE = 42
CLASS_NAMES = {
    0: "Normal",
    1: "Supraventricular premature",
    2: "Premature ventricular contraction",
    3: "Fusion of ventricular and normal",
    4: "Unclassifiable",
}


@dataclass(frozen=True)
class NormalizationStats:
    """Mean and standard deviation used to normalize ECG signals."""

    mean: float
    std: float


@dataclass(frozen=True)
class StratifiedSplit:
    """Container for the reusable 70/15/15 stratified split."""

    train_features: np.ndarray
    val_features: np.ndarray
    test_features: np.ndarray
    train_labels: np.ndarray
    val_labels: np.ndarray
    test_labels: np.ndarray
    split_info: dict


def load_mitbih_csv(csv_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load MIT-BIH heartbeat CSV data as feature and label arrays."""

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    data = pd.read_csv(csv_path, low_memory=False)

    if "Unnamed: 0" in data.columns:
        data = data.drop(columns=["Unnamed: 0"])

    required_columns = [*FEATURE_COLUMNS, "target"]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        preview = ", ".join(missing_columns[:8])
        if len(missing_columns) > 8:
            preview += ", ..."
        raise ValueError(f"CSV file is missing required column(s): {preview}")

    numeric_data = data[required_columns].apply(pd.to_numeric, errors="coerce")

    if numeric_data.isna().any().any():
        bad_rows = int(numeric_data.isna().any(axis=1).sum())
        raise ValueError(f"{csv_path} contains {bad_rows} row(s) with non-numeric values.")

    target_values = numeric_data["target"].to_numpy(dtype=np.float32)
    if not np.all(np.equal(np.mod(target_values, 1), 0)):
        raise ValueError("Target labels must be integer class ids.")

    features = numeric_data[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    labels = target_values.astype(np.int64)

    invalid_labels = sorted(set(labels.tolist()) - set(range(NUM_CLASSES)))
    if invalid_labels:
        raise ValueError(f"Found labels outside [0, {NUM_CLASSES - 1}]: {invalid_labels}")

    return features, labels


def stratified_train_val_test_split(
    features: np.ndarray,
    labels: np.ndarray,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    random_state: int = SPLIT_RANDOM_STATE,
) -> StratifiedSplit:
    """Create a reproducible stratified 70/15/15 train-validation-test split."""

    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0):
        raise ValueError("train_ratio, val_ratio, and test_ratio must sum to 1.0.")

    train_features, temp_features, train_labels, temp_labels = train_test_split(
        features,
        labels,
        test_size=val_ratio + test_ratio,
        random_state=random_state,
        stratify=labels,
    )

    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_features, test_features, val_labels, test_labels = train_test_split(
        temp_features,
        temp_labels,
        test_size=relative_test_ratio,
        random_state=random_state,
        stratify=temp_labels,
    )

    split_info = {
        "random_state": random_state,
        "train_ratio": train_ratio,
        "validation_ratio": val_ratio,
        "test_ratio": test_ratio,
        "train_samples": int(len(train_labels)),
        "validation_samples": int(len(val_labels)),
        "test_samples": int(len(test_labels)),
        "train_class_counts": _class_counts(train_labels),
        "validation_class_counts": _class_counts(val_labels),
        "test_class_counts": _class_counts(test_labels),
    }

    return StratifiedSplit(
        train_features=train_features,
        val_features=val_features,
        test_features=test_features,
        train_labels=train_labels,
        val_labels=val_labels,
        test_labels=test_labels,
        split_info=split_info,
    )


def _class_counts(labels: np.ndarray) -> dict[int, int]:
    counts = np.bincount(labels.astype(np.int64), minlength=NUM_CLASSES)
    return {class_id: int(count) for class_id, count in enumerate(counts)}


def compute_normalization_stats(features: np.ndarray) -> NormalizationStats:
    """Compute global normalization statistics from training features."""

    mean = float(features.mean())
    std = float(features.std())
    return NormalizationStats(mean=mean, std=max(std, 1e-8))


class ECGDataset(Dataset):
    """Custom PyTorch Dataset for MIT-BIH ECG heartbeat classification.

    The dataset can read directly from a CSV file or receive pre-split arrays.
    It normalizes signals and optionally applies lightweight training-time
    augmentation: Gaussian noise, amplitude scaling, and small temporal shifts.
    """

    def __init__(
        self,
        csv_path: Optional[str | Path] = None,
        features: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
        stats: Optional[NormalizationStats] = None,
        normalize: bool = True,
        cnn_input: bool = True,
        augment: bool = False,
        noise_std: float = 0.01,
        scale_range: Tuple[float, float] = (0.9, 1.1),
        max_shift: int = 5,
    ) -> None:
        if csv_path is not None:
            features, labels = load_mitbih_csv(csv_path)
        elif features is None or labels is None:
            raise ValueError("Provide either csv_path or both features and labels.")

        if features is None or labels is None:
            raise ValueError("Features and labels could not be loaded.")
        if features.shape[1] != SIGNAL_LENGTH:
            raise ValueError(f"Expected {SIGNAL_LENGTH} ECG values, got {features.shape[1]}.")
        if len(features) != len(labels):
            raise ValueError("Features and labels must have the same number of rows.")

        self.features = features.astype(np.float32, copy=True)
        self.labels = labels.astype(np.int64, copy=True)
        self.normalize = normalize
        self.cnn_input = cnn_input
        self.augment = augment
        self.noise_std = noise_std
        self.scale_range = scale_range
        self.max_shift = int(max_shift)
        self.stats = stats or compute_normalization_stats(self.features)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        signal = self.features[index].copy()
        label = int(self.labels[index])

        if self.normalize:
            signal = (signal - self.stats.mean) / self.stats.std

        if self.augment:
            signal = self._augment(signal)

        signal_tensor = torch.tensor(signal, dtype=torch.float32)
        if self.cnn_input:
            signal_tensor = signal_tensor.unsqueeze(0)

        label_tensor = torch.tensor(label, dtype=torch.long)
        return signal_tensor, label_tensor

    def _augment(self, signal: np.ndarray) -> np.ndarray:
        """Apply random ECG augmentations used only for training samples."""

        if self.noise_std > 0:
            noise = np.random.normal(0.0, self.noise_std, size=signal.shape).astype(np.float32)
            signal = signal + noise

        low, high = self.scale_range
        if high > 0 and high >= low:
            signal = signal * np.random.uniform(low, high)

        if self.max_shift > 0:
            shift = np.random.randint(-self.max_shift, self.max_shift + 1)
            signal = self._zero_padded_shift(signal, shift)

        return signal.astype(np.float32)

    @staticmethod
    def _zero_padded_shift(signal: np.ndarray, shift: int) -> np.ndarray:
        """Shift signal left/right without wraparound artifacts."""

        if shift == 0:
            return signal

        shifted = np.zeros_like(signal)
        if shift > 0:
            shifted[shift:] = signal[:-shift]
        else:
            shifted[:shift] = signal[-shift:]
        return shifted

    @property
    def class_counts(self) -> dict[int, int]:
        return _class_counts(self.labels)


def normalize_signal(
    signal: Sequence[float] | np.ndarray,
    stats: NormalizationStats,
) -> np.ndarray:
    """Normalize a single ECG signal using saved training statistics."""

    signal_array = np.asarray(signal, dtype=np.float32)
    if signal_array.shape[0] != SIGNAL_LENGTH:
        raise ValueError(f"Expected {SIGNAL_LENGTH} ECG values, got {signal_array.shape[0]}.")
    return (signal_array - stats.mean) / stats.std
