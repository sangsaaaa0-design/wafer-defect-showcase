from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
SHOWCASE_DIR = ROOT / "showcase_assets"

LABELS = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Random",
    "Scratch",
    "Near-full",
]

MODEL_COLUMNS = {
    "random_forest": "RandomForest",
    "extra_trees": "ExtraTrees",
    "small_cnn": "SmallCNN64OOF",
    "hybrid": "HybridRandomForestOOF",
}

CLASS_DESCRIPTIONS = {
    "Center": "Defects clustered near the wafer center.",
    "Donut": "Ring-like pattern around the center, leaving the middle relatively clear.",
    "Edge-Loc": "Localized defect cluster near the wafer edge.",
    "Edge-Ring": "Defects arranged as a ring around the wafer boundary.",
    "Loc": "Localized defect cluster away from a full edge ring.",
    "Random": "Scattered defects without a strong geometric pattern.",
    "Scratch": "Long, thin, line-like defect structure.",
    "Near-full": "Defects cover almost the entire valid wafer region.",
}


def _load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _make_prediction_columns(
    manifest: pd.DataFrame,
    model_key: str,
    probabilities: np.ndarray,
) -> None:
    prediction_index = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    sorted_probs = np.sort(probabilities, axis=1)
    margin = sorted_probs[:, -1] - sorted_probs[:, -2]
    manifest[f"{model_key}_pred"] = [LABELS[index] for index in prediction_index]
    manifest[f"{model_key}_confidence"] = confidence
    manifest[f"{model_key}_margin"] = margin
    manifest[f"{model_key}_correct"] = manifest[f"{model_key}_pred"] == manifest["true_label"]


def _select_examples(
    manifest: pd.DataFrame,
    label: str,
    *,
    count: int,
    split: str = "test",
) -> list[str]:
    subset = manifest[
        (manifest["true_label"] == label)
        & (manifest["split"] == split)
        & (manifest["hybrid_correct"])
    ].sort_values("hybrid_confidence", ascending=False)
    return subset["sample_id"].head(count).tolist()


def _find_confusion_case(manifest: pd.DataFrame, true_label: str, pred_label: str) -> str | None:
    subset = manifest[
        (manifest["split"] == "test")
        & (manifest["true_label"] == true_label)
        & (manifest["hybrid_pred"] == pred_label)
    ].sort_values("hybrid_confidence", ascending=False)
    if subset.empty:
        return None
    return str(subset.iloc[0]["sample_id"])


def _dominant_value(series: pd.Series) -> str:
    counts = series.value_counts()
    if counts.empty:
        return "Unknown"
    return str(counts.index[0])


def _build_lot_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for lot_name, lot_frame in manifest.groupby("lotName", sort=False):
        dominant_true = _dominant_value(lot_frame["true_label"])
        dominant_pred = _dominant_value(lot_frame["hybrid_pred"])
        dominant_true_share = float((lot_frame["true_label"] == dominant_true).mean())
        records.append(
            {
                "lotName": lot_name,
                "split": str(lot_frame["split"].iloc[0]),
                "wafer_count": int(len(lot_frame)),
                "unique_true_labels": int(lot_frame["true_label"].nunique()),
                "dominant_true_label": dominant_true,
                "dominant_pred_label": dominant_pred,
                "dominant_true_share": dominant_true_share,
                "hybrid_accuracy": float(lot_frame["hybrid_correct"].mean()),
                "hybrid_mean_confidence": float(lot_frame["hybrid_confidence"].mean()),
                "hybrid_min_confidence": float(lot_frame["hybrid_confidence"].min()),
                "hard_case_rate": float(lot_frame["hard_case"].mean()),
                "disagreement_rate": float(lot_frame["model_disagreement"].mean()),
                "mean_defect_density": float(lot_frame["defect_density"].mean()),
                "mean_radial_mean": float(lot_frame["radial_mean"].mean()),
                "mean_edge_distance": float(lot_frame["edge_distance_mean"].mean()),
                "mean_skeleton_fill": float(lot_frame["skeleton_fill_ratio"].mean()),
            }
        )
    return pd.DataFrame.from_records(records).sort_values(
        ["split", "hybrid_accuracy", "wafer_count"],
        ascending=[True, True, False],
    )


def main() -> int:
    SHOWCASE_DIR.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(ARTIFACTS_DIR / "processed" / "metadata.csv")
    features = np.load(ARTIFACTS_DIR / "processed" / "tabular_features.npz")["features"].astype(np.float32)
    feature_names = _load_json(ARTIFACTS_DIR / "processed" / "feature_names.json")
    feature_index = {name: idx for idx, name in enumerate(feature_names)}

    cnn_blob = np.load(ARTIFACTS_DIR / "models" / "small_cnn_oof" / "cnn_probability_features.npz")
    train_ids = cnn_blob["train_sample_ids"].astype(str)
    val_ids = cnn_blob["val_sample_ids"].astype(str)
    test_ids = cnn_blob["test_sample_ids"].astype(str)
    train_probs = cnn_blob["train_oof_probabilities"].astype(np.float32)
    val_probs = cnn_blob["val_probabilities"].astype(np.float32)
    test_probs = cnn_blob["test_probabilities"].astype(np.float32)

    id_to_index = {sample_id: idx for idx, sample_id in enumerate(metadata["sample_id"].astype(str))}
    small_cnn_probs = np.zeros((len(metadata), len(LABELS)), dtype=np.float32)
    for sample_ids, probabilities in [
        (train_ids, train_probs),
        (val_ids, val_probs),
        (test_ids, test_probs),
    ]:
        for sample_id, probability in zip(sample_ids, probabilities, strict=True):
            small_cnn_probs[id_to_index[sample_id]] = probability

    random_forest_bundle = joblib.load(ARTIFACTS_DIR / "models" / "random_forest.joblib")
    extra_trees_bundle = joblib.load(ARTIFACTS_DIR / "models" / "extra_trees.joblib")
    hybrid_bundle = joblib.load(ARTIFACTS_DIR / "models" / "hybrid_random_forest.joblib")

    random_forest_model = random_forest_bundle["model"]
    extra_trees_model = extra_trees_bundle["model"]
    hybrid_model = hybrid_bundle["model"]

    random_forest_probs = random_forest_model.predict_proba(features).astype(np.float32)
    extra_trees_probs = extra_trees_model.predict_proba(features).astype(np.float32)
    hybrid_features = np.concatenate([features, small_cnn_probs], axis=1)
    hybrid_probs = hybrid_model.predict_proba(hybrid_features).astype(np.float32)

    manifest = metadata.copy()
    manifest["array_index"] = np.arange(len(manifest), dtype=np.int64)
    manifest["true_label"] = manifest["label"]
    manifest["hard_case"] = False
    manifest["defect_density"] = metadata["defect_pixels"] / metadata["valid_pixels"].clip(lower=1)
    manifest["raw_height"] = metadata["raw_height"]
    manifest["raw_width"] = metadata["raw_width"]

    for feature_name in [
        "defect_ratio",
        "radial_mean",
        "edge_distance_mean",
        "largest_component_anisotropy",
        "skeleton_fill_ratio",
    ]:
        manifest[feature_name] = features[:, feature_index[feature_name]]

    _make_prediction_columns(manifest, "random_forest", random_forest_probs)
    _make_prediction_columns(manifest, "extra_trees", extra_trees_probs)
    _make_prediction_columns(manifest, "small_cnn", small_cnn_probs)
    _make_prediction_columns(manifest, "hybrid", hybrid_probs)

    manifest["hard_case"] = (~manifest["hybrid_correct"]) | (manifest["hybrid_confidence"] < 0.55)
    manifest["model_disagreement"] = (
        manifest[["random_forest_pred", "extra_trees_pred", "small_cnn_pred", "hybrid_pred"]].nunique(axis=1) > 1
    )

    keep_columns = [
        "array_index",
        "sample_id",
        "split",
        "lotName",
        "waferIndex",
        "true_label",
        "valid_pixels",
        "defect_pixels",
        "defect_density",
        "raw_height",
        "raw_width",
        "defect_ratio",
        "radial_mean",
        "edge_distance_mean",
        "largest_component_anisotropy",
        "skeleton_fill_ratio",
        "random_forest_pred",
        "random_forest_confidence",
        "random_forest_margin",
        "random_forest_correct",
        "extra_trees_pred",
        "extra_trees_confidence",
        "extra_trees_margin",
        "extra_trees_correct",
        "small_cnn_pred",
        "small_cnn_confidence",
        "small_cnn_margin",
        "small_cnn_correct",
        "hybrid_pred",
        "hybrid_confidence",
        "hybrid_margin",
        "hybrid_correct",
        "hard_case",
        "model_disagreement",
    ]
    manifest[keep_columns].to_csv(SHOWCASE_DIR / "app_manifest.csv", index=False)
    _build_lot_summary(manifest[keep_columns]).to_csv(SHOWCASE_DIR / "lot_summary.csv", index=False)

    np.savez_compressed(
        SHOWCASE_DIR / "model_probabilities.npz",
        random_forest=random_forest_probs,
        extra_trees=extra_trees_probs,
        small_cnn=small_cnn_probs,
        hybrid=hybrid_probs,
        sample_ids=metadata["sample_id"].astype(str).to_numpy(),
    )

    class_examples = {label: _select_examples(manifest, label, count=5) for label in LABELS}
    hero_samples = [
        examples[0]
        for label, examples in class_examples.items()
        if examples
        for _ in [label]
    ][:6]

    scratch_error = _find_confusion_case(manifest, "Scratch", "Loc")
    edge_loc_error = _find_confusion_case(manifest, "Edge-Loc", "Edge-Ring")
    loc_error = _find_confusion_case(manifest, "Loc", "Center")

    presentation_sequence: list[dict[str, str]] = []
    if hero_samples:
        presentation_sequence.append(
            {
                "title": "Strong Showcase Example",
                "sample_id": hero_samples[0],
                "note": "Start with a clean, high-confidence prediction to establish trust.",
            },
        )
    scratch_examples = class_examples.get("Scratch", [])
    if scratch_examples:
        presentation_sequence.append(
            {
                "title": "Scratch Pattern",
                "sample_id": scratch_examples[0],
                "note": "Use this case to explain why line-like skeleton features matter.",
            },
        )
    if scratch_error:
        presentation_sequence.append(
            {
                "title": "Scratch vs Loc Confusion",
                "sample_id": scratch_error,
                "note": "Show that even strong models still struggle on fine-grained edge cases.",
            },
        )
    edge_loc_examples = class_examples.get("Edge-Loc", [])
    if edge_loc_examples:
        presentation_sequence.append(
            {
                "title": "Edge-Loc Example",
                "sample_id": edge_loc_examples[0],
                "note": "Use this to explain edge-aware features and localization near the wafer boundary.",
            },
        )
    donut_examples = class_examples.get("Donut", [])
    if donut_examples:
        presentation_sequence.append(
            {
                "title": "Rare Class Example",
                "sample_id": donut_examples[0],
                "note": "Mention that donut-like cases are rarer and therefore harder to learn robustly.",
            },
        )

    save_payload = {
        "hero_samples": hero_samples,
        "class_examples": class_examples,
        "interesting_errors": {
            "Scratch_to_Loc": scratch_error,
            "Edge-Loc_to_Edge-Ring": edge_loc_error,
            "Loc_to_Center": loc_error,
        },
        "presentation_sequence": presentation_sequence,
    }
    (SHOWCASE_DIR / "presentation_cases.json").write_text(
        json.dumps(save_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (SHOWCASE_DIR / "class_descriptions.json").write_text(
        json.dumps(CLASS_DESCRIPTIONS, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    report_summary = {
        "selected_best_model": _load_json(REPORTS_DIR / "selection_summary.json")["best_model_selected_by_val_macro_f1"],
        "test_metrics": (
            pd.read_csv(REPORTS_DIR / "experiment_results.csv")
            .query("split == 'test'")
            .sort_values("macro_f1", ascending=False)
            .to_dict(orient="records")
        ),
    }
    (SHOWCASE_DIR / "app_summary.json").write_text(
        json.dumps(report_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
