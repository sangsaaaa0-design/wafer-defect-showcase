from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from sklearn.model_selection import StratifiedGroupKFold

from .constants import LABEL_TO_INDEX, SPLIT_ORDER, SPLIT_TO_INDEX, TARGET_LABELS
from .features import extract_handcrafted_features
from .io import ensure_dir, load_dataframe, load_json, save_dataframe, save_json

IMAGE_CHANNEL_NAMES = [
    "valid_mask",
    "defect_mask",
    "edge_distance",
    "center_distance",
]


@dataclass
class PreprocessedDataset:
    metadata: pd.DataFrame
    images: np.ndarray
    features: np.ndarray
    feature_names: list[str]
    channel_names: list[str]
    image_size: int


def unwrap_scalar(value: object) -> str:
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ""
        return str(value.reshape(-1)[0])
    if isinstance(value, list):
        if not value:
            return ""
        return str(value[0])
    if pd.isna(value):
        return ""
    return str(value)


def make_sample_id(lot_name: str, wafer_index: float) -> str:
    return f"{lot_name}__{int(wafer_index)}"


def load_lswmd(input_path: Path) -> pd.DataFrame:
    return pd.read_pickle(input_path)


def build_metadata(raw_frame: pd.DataFrame) -> pd.DataFrame:
    label_series = raw_frame["failureType"].map(unwrap_scalar)
    train_test_label = raw_frame["trianTestLabel"].map(unwrap_scalar)
    subset = raw_frame.loc[label_series.isin(TARGET_LABELS), ["waferMap", "dieSize", "lotName", "waferIndex"]].copy()
    subset = subset.reset_index(names="source_index")
    subset["label"] = label_series[label_series.isin(TARGET_LABELS)].values
    subset["label_index"] = subset["label"].map(LABEL_TO_INDEX).astype(np.int64)
    subset["original_split"] = train_test_label[label_series.isin(TARGET_LABELS)].values
    subset["sample_id"] = subset.apply(
        lambda row: make_sample_id(str(row["lotName"]), float(row["waferIndex"])),
        axis=1,
    )
    subset["raw_height"] = subset["waferMap"].map(lambda wafer: int(wafer.shape[0]))
    subset["raw_width"] = subset["waferMap"].map(lambda wafer: int(wafer.shape[1]))
    subset["valid_pixels"] = subset["waferMap"].map(lambda wafer: int(np.count_nonzero(wafer > 0)))
    subset["defect_pixels"] = subset["waferMap"].map(lambda wafer: int(np.count_nonzero(wafer == 2)))
    return subset


def assign_group_splits(metadata: pd.DataFrame, seed: int) -> pd.DataFrame:
    split_frame = metadata.copy()
    X = np.zeros((len(split_frame), 1), dtype=np.float32)
    y = split_frame["label_index"].to_numpy()
    groups = split_frame["lotName"].astype(str).to_numpy()

    outer_splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_val_idx, test_idx = next(outer_splitter.split(X, y, groups))

    inner_splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    inner_train_idx, inner_val_idx = next(
        inner_splitter.split(X[train_val_idx], y[train_val_idx], groups[train_val_idx]),
    )
    train_idx = train_val_idx[inner_train_idx]
    val_idx = train_val_idx[inner_val_idx]

    split = np.empty(len(split_frame), dtype=object)
    split[train_idx] = "train"
    split[val_idx] = "val"
    split[test_idx] = "test"

    split_frame["split"] = split
    split_frame["split_index"] = split_frame["split"].map(SPLIT_TO_INDEX).astype(np.int64)
    return split_frame


def crop_to_valid(valid_mask: np.ndarray, defect_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid_coords = np.column_stack(np.nonzero(valid_mask))
    row_min, col_min = valid_coords.min(axis=0)
    row_max, col_max = valid_coords.max(axis=0)
    return (
        valid_mask[row_min : row_max + 1, col_min : col_max + 1],
        defect_mask[row_min : row_max + 1, col_min : col_max + 1],
    )


def pad_to_square(array: np.ndarray) -> np.ndarray:
    height, width = array.shape
    side = max(height, width)
    canvas = np.zeros((side, side), dtype=array.dtype)
    row_offset = (side - height) // 2
    col_offset = (side - width) // 2
    canvas[row_offset : row_offset + height, col_offset : col_offset + width] = array
    return canvas


def resize_binary(array: np.ndarray, image_size: int) -> np.ndarray:
    squared = pad_to_square(array.astype(np.uint8) * 255)
    resized = cv2.resize(squared, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
    return resized.astype(np.uint8)


def resize_float(array: np.ndarray, image_size: int) -> np.ndarray:
    squared = pad_to_square(array.astype(np.float32))
    resized = cv2.resize(squared, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    resized = np.clip(resized, 0.0, 1.0)
    return np.rint(resized * 255.0).astype(np.uint8)


def build_center_distance_map(valid_mask: np.ndarray) -> np.ndarray:
    valid_coords = np.column_stack(np.nonzero(valid_mask))
    center = valid_coords.mean(axis=0, keepdims=True)
    row_grid, col_grid = np.indices(valid_mask.shape, dtype=np.float32)
    distances = np.sqrt((row_grid - center[0, 0]) ** 2 + (col_grid - center[0, 1]) ** 2)
    scale = float(distances[valid_mask].max())
    if scale <= 0:
        scale = 1.0
    normalized = np.zeros_like(distances, dtype=np.float32)
    normalized[valid_mask] = np.clip(distances[valid_mask] / scale, 0.0, 1.0)
    return normalized


def wafer_to_tensor(wafer_map: np.ndarray, image_size: int) -> np.ndarray:
    valid_mask = wafer_map > 0
    defect_mask = wafer_map == 2
    valid_crop, defect_crop = crop_to_valid(valid_mask, defect_mask)

    valid_image = resize_binary(valid_crop, image_size)
    defect_image = resize_binary(defect_crop, image_size)
    edge_distance = ndi.distance_transform_edt(valid_crop)
    edge_scale = float(edge_distance[valid_crop].max())
    if edge_scale <= 0:
        edge_scale = 1.0
    edge_image = resize_float((edge_distance / edge_scale) * valid_crop.astype(np.float32), image_size)
    center_distance = build_center_distance_map(valid_crop)
    center_image = resize_float(center_distance, image_size)
    return np.stack([valid_image, defect_image, edge_image, center_image], axis=0)


def build_feature_matrix(wafer_maps: list[np.ndarray]) -> tuple[np.ndarray, list[str]]:
    rows: list[list[float]] = []
    feature_names: list[str] | None = None
    for index, wafer_map in enumerate(wafer_maps, start=1):
        feature_dict = extract_handcrafted_features(wafer_map)
        if feature_names is None:
            feature_names = list(feature_dict.keys())
        rows.append([feature_dict[name] for name in feature_names])
        if index % 1000 == 0:
            print(f"[features] processed {index}/{len(wafer_maps)} wafers")
    return np.asarray(rows, dtype=np.float32), feature_names or []


def build_tensor_array(wafer_maps: list[np.ndarray], image_size: int) -> np.ndarray:
    tensor_rows = np.zeros((len(wafer_maps), len(IMAGE_CHANNEL_NAMES), image_size, image_size), dtype=np.uint8)
    for index, wafer_map in enumerate(wafer_maps, start=1):
        tensor_rows[index - 1] = wafer_to_tensor(wafer_map, image_size)
        if index % 1000 == 0:
            print(f"[tensors] processed {index}/{len(wafer_maps)} wafers")
    return tensor_rows


def build_preprocessed_dataset(input_path: Path, artifact_root: Path, image_size: int, seed: int) -> PreprocessedDataset:
    processed_dir = ensure_dir(artifact_root / "processed")
    raw_frame = load_lswmd(input_path)
    metadata = assign_group_splits(build_metadata(raw_frame), seed=seed)
    wafer_maps = metadata["waferMap"].tolist()
    images = build_tensor_array(wafer_maps, image_size=image_size)
    features, feature_names = build_feature_matrix(wafer_maps)

    slim_metadata = metadata.drop(columns=["waferMap"]).copy()
    save_dataframe(slim_metadata, processed_dir / "metadata.csv")
    np.savez_compressed(
        processed_dir / f"images_{image_size}.npz",
        images=images,
        sample_ids=slim_metadata["sample_id"].to_numpy(dtype=str),
        labels=slim_metadata["label_index"].to_numpy(dtype=np.int64),
        splits=slim_metadata["split"].to_numpy(dtype=str),
    )
    np.savez_compressed(
        processed_dir / "tabular_features.npz",
        features=features,
        sample_ids=slim_metadata["sample_id"].to_numpy(dtype=str),
        labels=slim_metadata["label_index"].to_numpy(dtype=np.int64),
    )
    save_json(feature_names, processed_dir / "feature_names.json")
    save_json(IMAGE_CHANNEL_NAMES, processed_dir / "image_channel_names.json")

    split_summary: dict[str, dict[str, int]] = {}
    for split_name in SPLIT_ORDER:
        split_counts = (
            slim_metadata.loc[slim_metadata["split"] == split_name, "label"]
            .value_counts()
            .reindex(TARGET_LABELS, fill_value=0)
            .astype(int)
            .to_dict()
        )
        split_summary[split_name] = split_counts
    save_json(
        {
            "seed": seed,
            "image_size": image_size,
            "image_channels": IMAGE_CHANNEL_NAMES,
            "feature_count": len(feature_names),
            "sample_count": int(len(slim_metadata)),
            "lot_count": int(slim_metadata["lotName"].nunique()),
            "split_class_counts": split_summary,
            "group_overlap": {
                "train_val": int(
                    len(
                        set(slim_metadata.loc[slim_metadata["split"] == "train", "lotName"]).intersection(
                            slim_metadata.loc[slim_metadata["split"] == "val", "lotName"],
                        ),
                    ),
                ),
                "train_test": int(
                    len(
                        set(slim_metadata.loc[slim_metadata["split"] == "train", "lotName"]).intersection(
                            slim_metadata.loc[slim_metadata["split"] == "test", "lotName"],
                        ),
                    ),
                ),
                "val_test": int(
                    len(
                        set(slim_metadata.loc[slim_metadata["split"] == "val", "lotName"]).intersection(
                            slim_metadata.loc[slim_metadata["split"] == "test", "lotName"],
                        ),
                    ),
                ),
            },
        },
        processed_dir / "preprocess_summary.json",
    )
    return PreprocessedDataset(
        metadata=slim_metadata,
        images=images,
        features=features,
        feature_names=feature_names,
        channel_names=list(IMAGE_CHANNEL_NAMES),
        image_size=image_size,
    )


def load_preprocessed_dataset(artifact_root: Path, image_size: int) -> PreprocessedDataset:
    processed_dir = artifact_root / "processed"
    metadata = load_dataframe(processed_dir / "metadata.csv")
    image_blob = np.load(processed_dir / f"images_{image_size}.npz")
    feature_blob = np.load(processed_dir / "tabular_features.npz")
    feature_names = load_json(processed_dir / "feature_names.json")
    channel_names = load_json(processed_dir / "image_channel_names.json")
    return PreprocessedDataset(
        metadata=metadata,
        images=image_blob["images"],
        features=feature_blob["features"].astype(np.float32),
        feature_names=list(feature_names),
        channel_names=list(channel_names),
        image_size=image_size,
    )
