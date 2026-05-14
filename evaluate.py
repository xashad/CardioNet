"""Evaluate a trained ECG classifier on MIT-BIH heartbeat test data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from src.dataset import (
    CLASS_NAMES,
    NUM_CLASSES,
    ECGDataset,
    NormalizationStats,
    load_mitbih_csv,
    stratified_train_val_test_split,
)
from src.models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained ECG classifier.")
    parser.add_argument("--data-csv", type=str, default="data/MIT-BIH.csv")
    parser.add_argument("--model-path", type=str, default="results/best_cnn_model.pth")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(model_path: str | Path, device: torch.device) -> Tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(model_path, map_location=device)
    if "model_state_dict" not in checkpoint:
        raise ValueError(
            "Checkpoint must contain 'model_state_dict'. Train with train.py first."
        )

    model_name = checkpoint.get("model_name", "cnn")
    num_classes = int(checkpoint.get("num_classes", NUM_CLASSES))
    model = build_model(model_name, num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


@torch.no_grad()
def predict_all(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    all_predictions = []
    all_labels = []

    for signals, labels in loader:
        signals = signals.to(device)
        logits = model(signals)
        predictions = logits.argmax(dim=1).cpu().numpy()
        all_predictions.extend(predictions)
        all_labels.extend(labels.numpy())

    return np.asarray(all_labels), np.asarray(all_predictions)


def save_confusion_matrix(cm: np.ndarray, class_names: list[str], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    threshold = cm.max() / 2.0 if cm.size else 0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            color = "white" if cm[row, col] > threshold else "black"
            ax.text(col, row, str(cm[row, col]), ha="center", va="center", color=color)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    model, checkpoint = load_checkpoint(args.model_path, device)
    model_name = checkpoint.get("model_name", "cnn")
    stats = NormalizationStats(
        mean=float(checkpoint.get("mean", 0.0)),
        std=float(checkpoint.get("std", 1.0)),
    )
    split_random_state = int(
        checkpoint.get("split_info", {}).get("random_state", 42)
    )
    features, labels = load_mitbih_csv(args.data_csv)
    split = stratified_train_val_test_split(
        features,
        labels,
        random_state=split_random_state,
    )

    dataset = ECGDataset(
        features=split.test_features,
        labels=split.test_labels,
        stats=stats,
        cnn_input=(model_name == "cnn"),
        augment=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    y_true, y_pred = predict_all(model, loader, device)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )
    accuracy = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    class_names = [CLASS_NAMES[i] for i in range(NUM_CLASSES)]

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        labels=list(range(NUM_CLASSES)),
        zero_division=0,
        output_dict=True,
    )
    metrics = {
        "accuracy": float(accuracy),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "model_path": str(args.model_path),
        "data_csv": str(args.data_csv),
        "evaluated_split": "test",
        "split_info": split.split_info,
    }

    metrics_path = results_dir / "metrics.json"
    confusion_path = results_dir / "confusion_matrix.png"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_confusion_matrix(cm, class_names, confusion_path)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"Evaluated untouched test samples: {split.split_info['test_samples']}")
    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved confusion matrix to: {confusion_path}")


if __name__ == "__main__":
    main()
