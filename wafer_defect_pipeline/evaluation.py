from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from .io import ensure_dir


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: list[str],
) -> tuple[dict[str, float], np.ndarray]:
    recalls = recall_score(y_true, y_pred, average=None, labels=np.arange(len(label_names)), zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    for label_name, recall in zip(label_names, recalls, strict=True):
        metrics[f"recall_{label_name}"] = float(recall)
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(len(label_names)))
    return metrics, matrix


def save_confusion_artifacts(
    matrix: np.ndarray,
    label_names: list[str],
    csv_path: Path,
    image_path: Path,
    title: str,
) -> None:
    ensure_dir(csv_path.parent)
    ensure_dir(image_path.parent)

    frame = pd.DataFrame(matrix, index=label_names, columns=label_names)
    frame.to_csv(csv_path)

    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(np.arange(len(label_names)), label_names, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(label_names)), label_names)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(title)
    threshold = matrix.max() / 2 if matrix.size else 0.0
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            value = matrix[row_index, col_index]
            axis.text(
                col_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(image_path, dpi=200)
    plt.close(figure)


def save_markdown_table(frame: pd.DataFrame, path: Path, float_columns: Iterable[str]) -> None:
    printable = frame.copy()
    for column in float_columns:
        printable[column] = printable[column].map(lambda value: f"{value:.4f}")
    ensure_dir(path.parent)
    path.write_text(printable.to_markdown(index=False), encoding="utf-8")
