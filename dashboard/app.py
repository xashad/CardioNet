"""Streamlit dashboard for ECG heartbeat arrhythmia classification."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import (
    CLASS_NAMES,
    FEATURE_COLUMNS,
    NUM_CLASSES,
    SIGNAL_LENGTH,
    NormalizationStats,
    normalize_signal,
)
from src.models import build_model


DEFAULT_MODEL_PATH = PROJECT_ROOT / "results" / "best_cnn_model.pth"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "results" / "metrics.json"
DEFAULT_DATASET_CSV = PROJECT_ROOT / "data" / "MIT-BIH.csv"
APP_TITLE = "CardioNet: Deep Learning Framework for ECG Arrhythmia Detection"


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🫀",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_model(model_path: str) -> Tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(model_path, map_location="cpu")
    model_name = checkpoint.get("model_name", "cnn")
    num_classes = int(checkpoint.get("num_classes", NUM_CLASSES))

    model = build_model(model_name, num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint


@st.cache_data(show_spinner=False)
def load_local_csv(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path, low_memory=False)


def extract_signal_and_label(row: pd.Series) -> Tuple[np.ndarray, int]:
    row = row.copy()

    if "Unnamed: 0" in row.index:
        row = row.drop(labels=["Unnamed: 0"])

    if "target" not in row.index:
        raise ValueError("CSV row must contain a target column.")

    label = int(row["target"])
    missing_features = [column for column in FEATURE_COLUMNS if column not in row.index]
    if missing_features:
        raise ValueError("CSV row is missing one or more ECG feature columns.")

    signal = row[FEATURE_COLUMNS].astype(np.float32).to_numpy()

    if len(signal) != SIGNAL_LENGTH:
        raise ValueError(f"Expected {SIGNAL_LENGTH} ECG values, got {len(signal)}.")

    return signal, label


def predict_signal(
    signal: np.ndarray,
    model: torch.nn.Module,
    checkpoint: dict,
) -> Tuple[int, np.ndarray]:
    stats = NormalizationStats(
        mean=float(checkpoint.get("mean", 0.0)),
        std=float(checkpoint.get("std", 1.0)),
    )

    normalized = normalize_signal(signal, stats)
    input_tensor = torch.tensor(normalized, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    prediction = int(probabilities.argmax())
    return prediction, probabilities


def plot_signal(signal: np.ndarray) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(np.arange(len(signal)), signal, linewidth=1.5)
    ax.set_title("ECG Signal")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm: list[list[int]], class_names: list[str]) -> plt.Figure:
    matrix = np.asarray(cm)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticklabels(class_names)

    threshold = matrix.max() / 2 if matrix.size else 0

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            color = "white" if matrix[row, col] > threshold else "black"
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color=color,
                fontsize=8,
            )

    fig.tight_layout()
    return fig


st.title(APP_TITLE)
st.markdown(
    "Deep learning-based ECG heartbeat classification using a custom 1D CNN implemented in PyTorch."
)

with st.sidebar:
    st.header("Configuration")

    model_path = Path(st.text_input("CNN model path", str(DEFAULT_MODEL_PATH)))
    metrics_path = Path(st.text_input("Metrics path", str(DEFAULT_METRICS_PATH)))

model = None
checkpoint = None

if model_path.exists():
    try:
        model, checkpoint = load_model(str(model_path))
        st.sidebar.success("CNN model loaded successfully.")
    except Exception as exc:
        st.sidebar.error(f"Could not load model: {exc}")
else:
    st.sidebar.warning("Model not found. Train the CNN first.")


dataframe = None

if DEFAULT_DATASET_CSV.exists():
    st.info(f"Using local dataset: `{DEFAULT_DATASET_CSV.relative_to(PROJECT_ROOT)}`")

    try:
        dataframe = load_local_csv(str(DEFAULT_DATASET_CSV))
    except Exception as exc:
        st.error(f"Could not load local dataset: {exc}")
else:
    st.warning("Place MIT-BIH.csv inside the data folder.")


if dataframe is not None and not dataframe.empty:
    st.divider()
    st.subheader("Single ECG Sample Prediction")

    max_index = len(dataframe) - 1
    sample_index = st.slider("Select sample index", 0, max_index, 0)

    try:
        signal, true_label = extract_signal_and_label(dataframe.iloc[sample_index])

        left, right = st.columns([2, 1])

        with left:
            st.pyplot(plot_signal(signal), clear_figure=True)

        with right:
            st.markdown("### Prediction Result")

            st.metric(
                "True Class",
                f"{true_label}: {CLASS_NAMES.get(true_label, 'Unknown')}",
            )

            if model is not None and checkpoint is not None:
                prediction, probabilities = predict_signal(signal, model, checkpoint)

                st.metric(
                    "Predicted Class",
                    f"{prediction}: {CLASS_NAMES.get(prediction, 'Unknown')}",
                )

                st.metric(
                    "Confidence",
                    f"{probabilities[prediction] * 100:.2f}%",
                )

                confidence_df = pd.DataFrame(
                    {
                        "Class": [CLASS_NAMES[i] for i in range(NUM_CLASSES)],
                        "Confidence": probabilities,
                    }
                )

                st.bar_chart(
                    confidence_df,
                    x="Class",
                    y="Confidence",
                    use_container_width=True,
                )
            else:
                st.warning("Model is not available for prediction.")

    except Exception as exc:
        st.error(f"Could not process selected sample: {exc}")


st.divider()
st.subheader("Evaluation Metrics")
st.caption("Metrics are computed on the untouched 15% test split from the stratified 70/15/15 split.")

if metrics_path.exists():
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

        metric_cols = st.columns(4)

        metric_cols[0].metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
        metric_cols[1].metric("Precision", f"{metrics.get('precision_weighted', 0):.4f}")
        metric_cols[2].metric("Recall", f"{metrics.get('recall_weighted', 0):.4f}")
        metric_cols[3].metric("F1-score", f"{metrics.get('f1_weighted', 0):.4f}")

        if "confusion_matrix" in metrics:
            class_names = metrics.get(
                "class_names",
                [CLASS_NAMES[i] for i in range(NUM_CLASSES)],
            )

            st.pyplot(
                plot_confusion_matrix(metrics["confusion_matrix"], class_names),
                clear_figure=True,
            )

    except Exception as exc:
        st.error(f"Could not load metrics: {exc}")
else:
    st.info("Run evaluate.py after training to generate results/metrics.json.")
