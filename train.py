"""Train ECG arrhythmia classifiers on the MIT-BIH heartbeat CSV dataset."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import (
    CLASS_NAMES,
    NUM_CLASSES,
    ECGDataset,
    compute_normalization_stats,
    load_mitbih_csv,
    stratified_train_val_test_split,
)
from src.models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ECG heartbeat classifier.")
    parser.add_argument("--data-csv", type=str, default="data/MIT-BIH.csv")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--model", choices=["cnn", "mlp"], default="cnn")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augment", action="store_true", help="Disable training augmentation.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for signals, labels in loader:
        signals = signals.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(signals)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for signals, labels in loader:
        signals = signals.to(device)
        labels = labels.to(device)

        logits = model(signals)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def save_training_curves(history: Dict[str, list[float]], output_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross entropy")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train")
    axes[1].plot(epochs, history["val_acc"], label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    features, labels = load_mitbih_csv(args.data_csv)
    split = stratified_train_val_test_split(features, labels, random_state=args.seed)

    stats = compute_normalization_stats(split.train_features)
    use_cnn_input = args.model == "cnn"
    train_dataset = ECGDataset(
        features=split.train_features,
        labels=split.train_labels,
        stats=stats,
        cnn_input=use_cnn_input,
        augment=not args.no_augment,
    )
    val_dataset = ECGDataset(
        features=split.val_features,
        labels=split.val_labels,
        stats=stats,
        cnn_input=use_cnn_input,
        augment=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = get_device()
    model = build_model(args.model, num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    history: Dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val_acc = -1.0
    checkpoint_path = results_dir / (
        "best_cnn_model.pth" if args.model == "cnn" else "best_mlp_model.pth"
    )

    print(f"Training {args.model.upper()} on {device}...")
    print(
        f"Train samples: {len(train_dataset)} | "
        f"Validation samples: {len(val_dataset)} | "
        f"Untouched test samples: {split.split_info['test_samples']}"
    )
    print(f"Normalization mean={stats.mean:.6f}, std={stats.std:.6f}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss {train_loss:.4f}, acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f}, acc {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_name": args.model,
                    "model_state_dict": model.state_dict(),
                    "num_classes": NUM_CLASSES,
                    "signal_length": split.train_features.shape[1],
                    "mean": stats.mean,
                    "std": stats.std,
                    "class_names": CLASS_NAMES,
                    "best_val_acc": best_val_acc,
                    "best_epoch": epoch,
                    "history": history,
                    "split_info": split.split_info,
                    "args": vars(args),
                },
                checkpoint_path,
            )

    curves_path = results_dir / f"{args.model}_training_curves.png"
    history_path = results_dir / f"{args.model}_training_history.json"
    save_training_curves(history, curves_path)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Saved best model to: {checkpoint_path}")
    print(f"Saved training curves to: {curves_path}")


if __name__ == "__main__":
    main()
