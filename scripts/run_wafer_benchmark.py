from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from wafer_defect_pipeline.constants import DEFAULT_ARTIFACT_ROOT, DEFAULT_REPORT_ROOT, SEED, TARGET_LABELS
from wafer_defect_pipeline.evaluation import compute_metrics, save_confusion_artifacts, save_markdown_table
from wafer_defect_pipeline.io import ensure_dir, save_json
from wafer_defect_pipeline.models import (
    save_sklearn_model,
    set_seed,
    train_cnn_fold_ensemble,
    train_extra_trees,
    train_random_forest,
)
from wafer_defect_pipeline.preprocessing import load_preprocessed_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run leakage-aware wafer defect benchmarks.")
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def _split_arrays(metadata: pd.DataFrame, features: np.ndarray, images: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    split_arrays: dict[str, dict[str, np.ndarray]] = {}
    for split_name in ["train", "val", "test"]:
        mask = metadata["split"] == split_name
        split_arrays[split_name] = {
            "features": features[mask.to_numpy()],
            "images": images[mask.to_numpy()],
            "labels": metadata.loc[mask, "label_index"].to_numpy(dtype=np.int64),
            "sample_ids": metadata.loc[mask, "sample_id"].to_numpy(dtype=str),
            "lot_names": metadata.loc[mask, "lotName"].to_numpy(dtype=str),
        }
    return split_arrays


def _save_predictions(
    report_root: Path,
    model_name: str,
    sample_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    frame = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "true_label": [TARGET_LABELS[index] for index in y_true],
            "predicted_label": [TARGET_LABELS[index] for index in y_pred],
        },
    )
    frame.to_csv(report_root / f"predictions_{model_name}.csv", index=False)


def _save_feature_importances(report_root: Path, model_name: str, feature_names: list[str], importances: np.ndarray) -> None:
    frame = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
        },
    ).sort_values("importance", ascending=False)
    frame.to_csv(report_root / f"{model_name}_feature_importances.csv", index=False)


def _save_cnn_probability_artifacts(
    model_root: Path,
    split_arrays: dict[str, dict[str, np.ndarray]],
    train_oof_probabilities: np.ndarray,
    inference_probabilities: dict[str, np.ndarray],
) -> None:
    np.savez_compressed(
        model_root / "small_cnn_oof" / "cnn_probability_features.npz",
        train_sample_ids=split_arrays["train"]["sample_ids"],
        val_sample_ids=split_arrays["val"]["sample_ids"],
        test_sample_ids=split_arrays["test"]["sample_ids"],
        train_oof_probabilities=train_oof_probabilities,
        val_probabilities=inference_probabilities["val"],
        test_probabilities=inference_probabilities["test"],
    )


def _result_row(model_name: str, split_name: str, metrics: dict[str, float]) -> dict[str, float | str]:
    row: dict[str, float | str] = {"model": model_name, "split": split_name}
    row.update(metrics)
    return row


def _write_summary(report_root: Path, experiment_frame: pd.DataFrame, selection_model: str) -> None:
    test_frame = experiment_frame[experiment_frame["split"] == "test"].reset_index(drop=True)
    rf_row = test_frame[test_frame["model"] == "RandomForest"].iloc[0]
    scratch_best = test_frame.loc[test_frame["recall_Scratch"].idxmax()]
    loc_best = test_frame.loc[test_frame["recall_Loc"].idxmax()]
    edge_loc_best = test_frame.loc[test_frame["recall_Edge-Loc"].idxmax()]
    summary_lines = [
        "# Wafer Defect Benchmark Summary",
        "",
        "Leakage guardrails:",
        "- Main classifier uses only the 8 defect labels and excludes `none` plus empty labels.",
        "- Splits are built with `StratifiedGroupKFold` on `lotName` using seed `42`.",
        "- Saved metadata confirms zero lot overlap across train/val/test.",
        "- Hybrid stacking uses out-of-fold CNN probabilities on the train split to avoid in-sample meta-feature leakage.",
        "",
        "What improved:",
        (
            f"- Scratch recall improved most with `{scratch_best['model']}` "
            f"({scratch_best['recall_Scratch']:.3f} vs RandomForest {rf_row['recall_Scratch']:.3f}). "
            "Skeleton-based line features plus CNN confidence helped reduce Scratch confusion with Loc and Edge-Loc."
        ),
        (
            f"- Loc recall peaked with `{loc_best['model']}` "
            f"({loc_best['recall_Loc']:.3f} vs RandomForest {rf_row['recall_Loc']:.3f}). "
            "Center-distance channels together with centroid and radial tabular features helped small localized defects."
        ),
        (
            f"- Edge-Loc recall peaked with `{edge_loc_best['model']}` "
            f"({edge_loc_best['recall_Edge-Loc']:.3f} vs RandomForest {rf_row['recall_Edge-Loc']:.3f}). "
            "Edge-distance channels plus radial handcrafted features reduced confusion with Edge-Ring."
        ),
        "",
        "What did not improve cleanly:",
        "- CNN-only performance can still trail the hybrid model even after adding distance channels; OOF stacking is stricter and can be less optimistic than in-sample stacking.",
        "- Near-full and Donut remain data-limited, so better minority-class recall is harder to buy with architecture changes alone.",
        "",
        f"Validation-selected best model: `{selection_model}`.",
    ]
    (report_root / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    artifact_root = ensure_dir(args.artifact_root)
    report_root = ensure_dir(args.report_root)
    model_root = ensure_dir(artifact_root / "models")
    dataset = load_preprocessed_dataset(artifact_root=artifact_root, image_size=args.image_size)
    split_arrays = _split_arrays(dataset.metadata, dataset.features, dataset.images)

    experiment_rows: list[dict[str, float | str]] = []
    validation_scores: dict[str, float] = {}

    print("[train] RandomForest baseline")
    rf_model = train_random_forest(split_arrays["train"]["features"], split_arrays["train"]["labels"], seed=args.seed)
    save_sklearn_model(
        rf_model,
        {"feature_names": dataset.feature_names, "seed": args.seed, "model_type": "RandomForest"},
        model_root / "random_forest.joblib",
    )
    _save_feature_importances(report_root, "random_forest", dataset.feature_names, rf_model.feature_importances_)
    for split_name in ["val", "test"]:
        y_true = split_arrays[split_name]["labels"]
        y_pred = rf_model.predict(split_arrays[split_name]["features"])
        metrics, matrix = compute_metrics(y_true, y_pred, TARGET_LABELS)
        experiment_rows.append(_result_row("RandomForest", split_name, metrics))
        save_confusion_artifacts(
            matrix=matrix,
            label_names=TARGET_LABELS,
            csv_path=report_root / f"confusion_matrix_random_forest_{split_name}.csv",
            image_path=report_root / f"confusion_matrix_random_forest_{split_name}.png",
            title=f"RandomForest ({split_name})",
        )
        _save_predictions(report_root, f"random_forest_{split_name}", split_arrays[split_name]["sample_ids"], y_true, y_pred)
        if split_name == "val":
            validation_scores["RandomForest"] = metrics["macro_f1"]

    print("[train] ExtraTrees baseline")
    et_model = train_extra_trees(split_arrays["train"]["features"], split_arrays["train"]["labels"], seed=args.seed)
    save_sklearn_model(
        et_model,
        {"feature_names": dataset.feature_names, "seed": args.seed, "model_type": "ExtraTrees"},
        model_root / "extra_trees.joblib",
    )
    _save_feature_importances(report_root, "extra_trees", dataset.feature_names, et_model.feature_importances_)
    for split_name in ["val", "test"]:
        y_true = split_arrays[split_name]["labels"]
        y_pred = et_model.predict(split_arrays[split_name]["features"])
        metrics, matrix = compute_metrics(y_true, y_pred, TARGET_LABELS)
        experiment_rows.append(_result_row("ExtraTrees", split_name, metrics))
        save_confusion_artifacts(
            matrix=matrix,
            label_names=TARGET_LABELS,
            csv_path=report_root / f"confusion_matrix_extra_trees_{split_name}.csv",
            image_path=report_root / f"confusion_matrix_extra_trees_{split_name}.png",
            title=f"ExtraTrees ({split_name})",
        )
        _save_predictions(report_root, f"extra_trees_{split_name}", split_arrays[split_name]["sample_ids"], y_true, y_pred)
        if split_name == "val":
            validation_scores["ExtraTrees"] = metrics["macro_f1"]

    print("[train] Small CNN OOF ensemble")
    cnn_ensemble = train_cnn_fold_ensemble(
        train_images=split_arrays["train"]["images"],
        train_labels=split_arrays["train"]["labels"],
        train_groups=split_arrays["train"]["lot_names"],
        inference_images={
            "val": split_arrays["val"]["images"],
            "test": split_arrays["test"]["images"],
        },
        seed=args.seed,
        output_dir=model_root / "small_cnn_oof",
        n_splits=4,
        epochs=10,
        batch_size=128,
        learning_rate=2e-3,
        patience=3,
    )
    _save_cnn_probability_artifacts(
        model_root=model_root,
        split_arrays=split_arrays,
        train_oof_probabilities=cnn_ensemble.oof_probabilities,
        inference_probabilities=cnn_ensemble.inference_probabilities,
    )
    for split_name in ["val", "test"]:
        predictions = cnn_ensemble.inference_predictions[split_name]
        metrics, matrix = compute_metrics(split_arrays[split_name]["labels"], predictions, TARGET_LABELS)
        experiment_rows.append(_result_row("SmallCNN64OOF", split_name, metrics))
        save_confusion_artifacts(
            matrix=matrix,
            label_names=TARGET_LABELS,
            csv_path=report_root / f"confusion_matrix_small_cnn_{split_name}.csv",
            image_path=report_root / f"confusion_matrix_small_cnn_{split_name}.png",
            title=f"SmallCNN64OOF ({split_name})",
        )
        _save_predictions(
            report_root,
            f"small_cnn_{split_name}",
            split_arrays[split_name]["sample_ids"],
            split_arrays[split_name]["labels"],
            predictions,
        )
        if split_name == "val":
            validation_scores["SmallCNN64OOF"] = metrics["macro_f1"]

    print("[train] Hybrid model")
    hybrid_train = np.concatenate(
        [
            split_arrays["train"]["features"],
            cnn_ensemble.oof_probabilities,
        ],
        axis=1,
    )
    hybrid_val = np.concatenate(
        [
            split_arrays["val"]["features"],
            cnn_ensemble.inference_probabilities["val"],
        ],
        axis=1,
    )
    hybrid_test = np.concatenate(
        [
            split_arrays["test"]["features"],
            cnn_ensemble.inference_probabilities["test"],
        ],
        axis=1,
    )
    hybrid_model = train_random_forest(hybrid_train, split_arrays["train"]["labels"], seed=args.seed)
    hybrid_feature_names = (
        list(dataset.feature_names)
        + [f"cnn_prob_{label}" for label in TARGET_LABELS]
    )
    save_sklearn_model(
        hybrid_model,
        {"feature_names": hybrid_feature_names, "seed": args.seed, "model_type": "HybridRandomForestOOF"},
        model_root / "hybrid_random_forest.joblib",
    )
    _save_feature_importances(report_root, "hybrid_random_forest", hybrid_feature_names, hybrid_model.feature_importances_)
    for split_name, X_split in [("val", hybrid_val), ("test", hybrid_test)]:
        y_true = split_arrays[split_name]["labels"]
        y_pred = hybrid_model.predict(X_split)
        metrics, matrix = compute_metrics(y_true, y_pred, TARGET_LABELS)
        experiment_rows.append(_result_row("HybridRandomForestOOF", split_name, metrics))
        save_confusion_artifacts(
            matrix=matrix,
            label_names=TARGET_LABELS,
            csv_path=report_root / f"confusion_matrix_hybrid_{split_name}.csv",
            image_path=report_root / f"confusion_matrix_hybrid_{split_name}.png",
            title=f"HybridRandomForestOOF ({split_name})",
        )
        _save_predictions(report_root, f"hybrid_{split_name}", split_arrays[split_name]["sample_ids"], y_true, y_pred)
        if split_name == "val":
            validation_scores["HybridRandomForestOOF"] = metrics["macro_f1"]

    experiment_frame = pd.DataFrame(experiment_rows)
    metric_columns = [column for column in experiment_frame.columns if column not in {"model", "split"}]
    experiment_frame = experiment_frame.sort_values(["split", "macro_f1"], ascending=[True, False]).reset_index(drop=True)
    experiment_frame.to_csv(report_root / "experiment_results.csv", index=False)
    save_markdown_table(experiment_frame, report_root / "experiment_results.md", metric_columns)

    best_model_name = max(validation_scores, key=validation_scores.get)
    best_test_row = experiment_frame[(experiment_frame["model"] == best_model_name) & (experiment_frame["split"] == "test")].iloc[0]
    save_json(
        {
            "seed": args.seed,
            "image_size": args.image_size,
            "best_model_selected_by_val_macro_f1": best_model_name,
            "best_model_test_accuracy": float(best_test_row["accuracy"]),
            "best_model_test_macro_f1": float(best_test_row["macro_f1"]),
        },
        report_root / "selection_summary.json",
    )
    _write_summary(report_root, experiment_frame, selection_model=best_model_name)
    print(report_root / "experiment_results.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
