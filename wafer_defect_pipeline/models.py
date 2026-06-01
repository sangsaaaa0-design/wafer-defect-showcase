from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .constants import TARGET_LABELS
from .io import ensure_dir, save_json


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_random_forest(X_train: np.ndarray, y_train: np.ndarray, seed: int) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=1,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    return model


def train_extra_trees(X_train: np.ndarray, y_train: np.ndarray, seed: int) -> ExtraTreesClassifier:
    model = ExtraTreesClassifier(
        n_estimators=700,
        max_features="sqrt",
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    return model


def save_sklearn_model(model: object, metadata: dict[str, object], output_path: Path) -> None:
    ensure_dir(output_path.parent)
    joblib.dump({"model": model, "metadata": metadata}, output_path)


class WaferDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = False) -> None:
        self.images = images
        self.labels = labels
        self.augment = augment

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = torch.from_numpy(self.images[index].astype(np.float32) / 255.0)
        label = torch.tensor(int(self.labels[index]), dtype=torch.long)
        if self.augment:
            image = self._augment(image)
        return image, label

    def _augment(self, image: torch.Tensor) -> torch.Tensor:
        rotations = int(torch.randint(0, 4, (1,)).item())
        image = torch.rot90(image, rotations, dims=(1, 2))
        if bool(torch.rand(1).item() < 0.5):
            image = torch.flip(image, dims=(1,))
        if bool(torch.rand(1).item() < 0.5):
            image = torch.flip(image, dims=(2,))
        return image


class SmallWaferCNN(nn.Module):
    def __init__(self, input_channels: int, num_classes: int, embedding_dim: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.25),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward_features(self, inputs: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(inputs)
        return self.projection(encoded)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        embedding = self.forward_features(inputs)
        return self.classifier(embedding)


@dataclass
class CnnTrainingResult:
    checkpoint_path: Path
    history: list[dict[str, float]]
    best_epoch: int
    best_val_macro_f1: float


@dataclass
class CnnEnsembleResult:
    checkpoint_paths: list[Path]
    oof_predictions: np.ndarray
    oof_probabilities: np.ndarray
    inference_predictions: dict[str, np.ndarray]
    inference_probabilities: dict[str, np.ndarray]
    fold_summaries: list[dict[str, float | int]]


def _build_loader(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
    augment: bool,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    dataset = WaferDataset(images=images, labels=labels, augment=augment)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
    )


def _class_weights(y_train: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y_train, minlength=len(TARGET_LABELS)).astype(np.float32)
    weights = counts.max() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    is_training = optimizer is not None
    model.train(is_training)
    losses: list[float] = []
    predictions: list[np.ndarray] = []
    labels: list[np.ndarray] = []

    for batch_images, batch_labels in loader:
        batch_images = batch_images.to(device)
        batch_labels = batch_labels.to(device)
        logits = model(batch_images)
        loss = criterion(logits, batch_labels)

        if is_training:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        losses.append(float(loss.detach().cpu().item()))
        predictions.append(torch.argmax(logits.detach(), dim=1).cpu().numpy())
        labels.append(batch_labels.detach().cpu().numpy())

    return float(np.mean(losses)), np.concatenate(labels), np.concatenate(predictions)


def train_cnn(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    val_images: np.ndarray,
    val_labels: np.ndarray,
    seed: int,
    output_dir: Path,
    epochs: int = 18,
    batch_size: int = 128,
    learning_rate: float = 2e-3,
    patience: int = 5,
) -> CnnTrainingResult:
    ensure_dir(output_dir)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallWaferCNN(input_channels=train_images.shape[1], num_classes=len(TARGET_LABELS)).to(device)
    criterion = nn.CrossEntropyLoss(weight=_class_weights(train_labels).to(device), label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    train_loader = _build_loader(train_images, train_labels, batch_size, shuffle=True, seed=seed, augment=True)
    val_loader = _build_loader(val_images, val_labels, batch_size, shuffle=False, seed=seed, augment=False)

    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_val_macro_f1 = float("-inf")
    bad_epochs = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        train_loss, train_true, train_pred = _run_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_true, val_pred = _run_epoch(model, val_loader, None, criterion, device)
        train_macro_f1 = float(f1_score(train_true, train_pred, average="macro", zero_division=0))
        val_macro_f1 = float(f1_score(val_true, val_pred, average="macro", zero_division=0))
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_macro_f1": train_macro_f1,
                "val_macro_f1": val_macro_f1,
            }
        )
        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())

    checkpoint_path = output_dir / "small_cnn_best.pt"
    torch.save(
        {
            "state_dict": best_state,
            "input_channels": int(train_images.shape[1]),
            "num_classes": len(TARGET_LABELS),
            "label_names": TARGET_LABELS,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_macro_f1,
        },
        checkpoint_path,
    )
    save_json(
        {
            "seed": seed,
            "epochs_requested": epochs,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_macro_f1,
            "history": history,
        },
        output_dir / "small_cnn_history.json",
    )
    return CnnTrainingResult(
        checkpoint_path=checkpoint_path,
        history=history,
        best_epoch=best_epoch,
        best_val_macro_f1=best_val_macro_f1,
    )


def train_cnn_fold_ensemble(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    train_groups: np.ndarray,
    inference_images: dict[str, np.ndarray],
    seed: int,
    output_dir: Path,
    n_splits: int = 4,
    epochs: int = 10,
    batch_size: int = 128,
    learning_rate: float = 2e-3,
    patience: int = 3,
) -> CnnEnsembleResult:
    ensure_dir(output_dir)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof_predictions = np.zeros(train_labels.shape[0], dtype=np.int64)
    oof_probabilities = np.zeros((train_labels.shape[0], len(TARGET_LABELS)), dtype=np.float32)
    inference_prob_sums = {
        split_name: np.zeros((images.shape[0], len(TARGET_LABELS)), dtype=np.float32)
        for split_name, images in inference_images.items()
    }

    fold_summaries: list[dict[str, float | int]] = []
    checkpoint_paths: list[Path] = []

    for fold_index, (fit_idx, holdout_idx) in enumerate(
        splitter.split(np.zeros((train_labels.shape[0], 1)), train_labels, train_groups),
        start=1,
    ):
        fold_dir = ensure_dir(output_dir / f"fold_{fold_index}")
        result = train_cnn(
            train_images=train_images[fit_idx],
            train_labels=train_labels[fit_idx],
            val_images=train_images[holdout_idx],
            val_labels=train_labels[holdout_idx],
            seed=seed + fold_index,
            output_dir=fold_dir,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            patience=patience,
        )
        model = load_cnn_checkpoint(result.checkpoint_path)
        holdout_predictions, holdout_probabilities, _ = predict_cnn(model, train_images[holdout_idx], batch_size=batch_size)
        oof_predictions[holdout_idx] = holdout_predictions.astype(np.int64)
        oof_probabilities[holdout_idx] = holdout_probabilities.astype(np.float32)

        checkpoint_paths.append(result.checkpoint_path)
        fold_summaries.append(
            {
                "fold": fold_index,
                "fit_samples": int(fit_idx.shape[0]),
                "holdout_samples": int(holdout_idx.shape[0]),
                "best_epoch": int(result.best_epoch),
                "best_val_macro_f1": float(result.best_val_macro_f1),
                "holdout_accuracy": float(accuracy_score(train_labels[holdout_idx], holdout_predictions)),
                "holdout_macro_f1": float(
                    f1_score(train_labels[holdout_idx], holdout_predictions, average="macro", zero_division=0),
                ),
            },
        )

        for split_name, split_images in inference_images.items():
            _, split_probabilities, _ = predict_cnn(model, split_images, batch_size=batch_size)
            inference_prob_sums[split_name] += split_probabilities.astype(np.float32) / float(n_splits)

    save_json(
        {
            "seed": seed,
            "n_splits": n_splits,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "patience": patience,
            "oof_accuracy": float(accuracy_score(train_labels, oof_predictions)),
            "oof_macro_f1": float(f1_score(train_labels, oof_predictions, average="macro", zero_division=0)),
            "folds": fold_summaries,
        },
        output_dir / "ensemble_summary.json",
    )
    inference_predictions = {
        split_name: probabilities.argmax(axis=1).astype(np.int64)
        for split_name, probabilities in inference_prob_sums.items()
    }
    return CnnEnsembleResult(
        checkpoint_paths=checkpoint_paths,
        oof_predictions=oof_predictions,
        oof_probabilities=oof_probabilities,
        inference_predictions=inference_predictions,
        inference_probabilities=inference_prob_sums,
        fold_summaries=fold_summaries,
    )


def load_cnn_checkpoint(checkpoint_path: Path, device: torch.device | None = None) -> SmallWaferCNN:
    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=target_device, weights_only=False)
    model = SmallWaferCNN(
        input_channels=int(checkpoint["input_channels"]),
        num_classes=int(checkpoint["num_classes"]),
    ).to(target_device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def predict_cnn(model: SmallWaferCNN, images: np.ndarray, batch_size: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    loader = _build_loader(images, np.zeros(images.shape[0], dtype=np.int64), batch_size, False, 0, False)
    logits_list: list[np.ndarray] = []
    embedding_list: list[np.ndarray] = []
    prediction_list: list[np.ndarray] = []

    with torch.no_grad():
        for batch_images, _ in loader:
            batch_images = batch_images.to(device)
            embeddings = model.forward_features(batch_images)
            logits = model.classifier(embeddings)
            predictions = torch.argmax(logits, dim=1)
            embedding_list.append(embeddings.cpu().numpy())
            logits_list.append(logits.cpu().numpy())
            prediction_list.append(predictions.cpu().numpy())

    logits_array = np.concatenate(logits_list)
    probability_array = torch.softmax(torch.from_numpy(logits_array), dim=1).numpy()
    embeddings_array = np.concatenate(embedding_list)
    predictions_array = np.concatenate(prediction_list)
    return predictions_array, probability_array, embeddings_array
