from __future__ import annotations

from collections import OrderedDict

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize


def _normalized_stats(values: np.ndarray) -> tuple[float, float, float, float]:
    if values.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    return (
        float(values.mean()),
        float(values.std()),
        float(values.min()),
        float(values.max()),
    )


def _component_stats(component_sizes: np.ndarray, defect_count: int) -> tuple[float, float, float, float]:
    if component_sizes.size == 0 or defect_count == 0:
        return 0.0, 0.0, 0.0, 0.0
    sorted_sizes = np.sort(component_sizes)[::-1]
    largest = float(sorted_sizes[0] / defect_count)
    second = float(sorted_sizes[1] / defect_count) if sorted_sizes.size > 1 else 0.0
    mean_ratio = float(component_sizes.mean() / defect_count)
    std_ratio = float(component_sizes.std() / defect_count)
    return largest, second, mean_ratio, std_ratio


def _pca_anisotropy(coords: np.ndarray) -> tuple[float, float]:
    if coords.shape[0] <= 1:
        return 0.0, 0.0
    centered = coords.astype(np.float32) - coords.mean(axis=0, keepdims=True)
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    sorted_values = np.sort(eigenvalues)[::-1]
    anisotropy = float(sorted_values[0] / (sorted_values[1] + 1e-6))
    major_vector = eigenvectors[:, int(np.argmax(eigenvalues))]
    orientation = float(np.abs(np.arctan2(major_vector[0], major_vector[1])) / np.pi)
    return anisotropy, orientation


def _pair_count(mask: np.ndarray, row_shift: int, col_shift: int) -> int:
    height, width = mask.shape
    if row_shift >= 0:
        source_rows = slice(0, height - row_shift)
        target_rows = slice(row_shift, height)
    else:
        source_rows = slice(-row_shift, height)
        target_rows = slice(0, height + row_shift)
    if col_shift >= 0:
        source_cols = slice(0, width - col_shift)
        target_cols = slice(col_shift, width)
    else:
        source_cols = slice(-col_shift, width)
        target_cols = slice(0, width + col_shift)
    return int(
        np.logical_and(
            mask[source_rows, source_cols],
            mask[target_rows, target_cols],
        ).sum(),
    )


def _orientation_entropy(mask: np.ndarray) -> float:
    orientation_counts = np.asarray(
        [
            _pair_count(mask, 0, 1),
            _pair_count(mask, 1, 0),
            _pair_count(mask, 1, 1),
            _pair_count(mask, 1, -1),
        ],
        dtype=np.float32,
    )
    total = float(orientation_counts.sum())
    if total <= 0:
        return 0.0
    probabilities = orientation_counts / total
    nonzero = probabilities[probabilities > 0]
    entropy = -np.sum(nonzero * np.log(nonzero))
    return float(entropy / np.log(4.0))


def _skeleton_stats(
    defect_mask: np.ndarray,
    defect_bbox_area: int,
    defect_count: int,
    valid_height: int,
    valid_width: int,
) -> tuple[float, float, float, float, float, float]:
    if defect_count == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    skeleton = skeletonize(defect_mask > 0)
    skeleton_count = int(skeleton.sum())
    if skeleton_count == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    neighbor_counts = ndi.convolve(
        skeleton.astype(np.int32),
        np.ones((3, 3), dtype=np.int32),
        mode="constant",
        cval=0,
    ) - skeleton.astype(np.int32)
    skeleton_neighbors = neighbor_counts[skeleton]
    endpoints_ratio = float(np.count_nonzero(skeleton_neighbors == 1) / skeleton_count)
    branchpoints_ratio = float(np.count_nonzero(skeleton_neighbors >= 3) / skeleton_count)
    skeleton_ratio = float(skeleton_count / max(defect_count, 1))
    skeleton_fill_ratio = float(skeleton_count / max(defect_bbox_area, 1))
    orientation_entropy = _orientation_entropy(skeleton)

    skeleton_coords = np.column_stack(np.nonzero(skeleton))
    row_span_ratio = float((skeleton_coords[:, 0].max() - skeleton_coords[:, 0].min() + 1) / max(valid_height, 1))
    col_span_ratio = float((skeleton_coords[:, 1].max() - skeleton_coords[:, 1].min() + 1) / max(valid_width, 1))
    return (
        skeleton_ratio,
        skeleton_fill_ratio,
        endpoints_ratio,
        branchpoints_ratio,
        orientation_entropy,
        row_span_ratio * col_span_ratio,
    )


def extract_handcrafted_features(wafer_map: np.ndarray) -> OrderedDict[str, float]:
    valid_mask = wafer_map > 0
    defect_mask = wafer_map == 2

    valid_coords = np.column_stack(np.nonzero(valid_mask))
    defect_coords = np.column_stack(np.nonzero(defect_mask))
    defect_count = int(defect_coords.shape[0])
    valid_count = int(valid_coords.shape[0])

    row_min, col_min = valid_coords.min(axis=0)
    row_max, col_max = valid_coords.max(axis=0)
    valid_height = int(row_max - row_min + 1)
    valid_width = int(col_max - col_min + 1)
    valid_area = max(valid_height * valid_width, 1)

    defect_row_min, defect_col_min = defect_coords.min(axis=0)
    defect_row_max, defect_col_max = defect_coords.max(axis=0)
    defect_height = int(defect_row_max - defect_row_min + 1)
    defect_width = int(defect_col_max - defect_col_min + 1)
    defect_bbox_area = max(defect_height * defect_width, 1)

    valid_center = valid_coords.mean(axis=0)
    defect_center = defect_coords.mean(axis=0)
    centered_defect = defect_coords.astype(np.float32) - valid_center.astype(np.float32)
    centered_valid = valid_coords.astype(np.float32) - valid_center.astype(np.float32)
    valid_radius = np.sqrt((centered_valid ** 2).sum(axis=1))
    radius_scale = float(np.percentile(valid_radius, 95))
    if radius_scale <= 0:
        radius_scale = float(valid_radius.max() + 1e-6)
    radial_distance = np.sqrt((centered_defect ** 2).sum(axis=1)) / (radius_scale + 1e-6)
    radial_mean, radial_std, radial_min, radial_max = _normalized_stats(radial_distance)

    distance_to_edge = ndi.distance_transform_edt(valid_mask)
    edge_values = distance_to_edge[defect_mask]
    edge_scale = float(distance_to_edge[valid_mask].max())
    edge_scale = edge_scale if edge_scale > 0 else 1.0
    edge_distance = edge_values / edge_scale
    edge_mean, edge_std, edge_min, edge_max = _normalized_stats(edge_distance)

    angles = np.mod(np.arctan2(centered_defect[:, 0], centered_defect[:, 1]), 2 * np.pi)
    ring_hist, _ = np.histogram(np.clip(radial_distance, 0.0, 0.999999), bins=np.linspace(0.0, 1.0, 7))
    sector_hist, _ = np.histogram(angles, bins=np.linspace(0.0, 2 * np.pi, 9))
    quadrant_hist, _, _ = np.histogram2d(
        centered_defect[:, 0] >= 0,
        centered_defect[:, 1] >= 0,
        bins=2,
        range=[[0.0, 1.0], [0.0, 1.0]],
    )

    row_projection = defect_mask.sum(axis=1).astype(np.float32)
    col_projection = defect_mask.sum(axis=0).astype(np.float32)
    row_peak = float(row_projection.max() / max(defect_count, 1))
    col_peak = float(col_projection.max() / max(defect_count, 1))
    active_rows_ratio = float(np.count_nonzero(row_projection) / max(valid_height, 1))
    active_cols_ratio = float(np.count_nonzero(col_projection) / max(valid_width, 1))

    component_labels, component_count = ndi.label(defect_mask)
    component_sizes = np.bincount(component_labels.ravel())[1:]
    largest_ratio, second_ratio, component_mean_ratio, component_std_ratio = _component_stats(
        component_sizes,
        defect_count,
    )
    largest_component_anisotropy = 0.0
    largest_component_orientation = 0.0
    largest_component_fill_ratio = 0.0
    if component_count > 0:
        largest_label = int(1 + np.argmax(component_sizes))
        largest_coords = np.column_stack(np.nonzero(component_labels == largest_label))
        largest_component_anisotropy, largest_component_orientation = _pca_anisotropy(largest_coords)
        largest_height = int(largest_coords[:, 0].max() - largest_coords[:, 0].min() + 1)
        largest_width = int(largest_coords[:, 1].max() - largest_coords[:, 1].min() + 1)
        largest_component_fill_ratio = float(component_sizes.max() / max(largest_height * largest_width, 1))

    global_anisotropy, global_orientation = _pca_anisotropy(defect_coords)
    (
        skeleton_ratio,
        skeleton_fill_ratio,
        skeleton_endpoints_ratio,
        skeleton_branchpoints_ratio,
        skeleton_orientation_entropy,
        skeleton_span_area_ratio,
    ) = _skeleton_stats(
        defect_mask=defect_mask,
        defect_bbox_area=defect_bbox_area,
        defect_count=defect_count,
        valid_height=valid_height,
        valid_width=valid_width,
    )

    features = OrderedDict()
    features["valid_pixels"] = float(valid_count)
    features["defect_pixels"] = float(defect_count)
    features["defect_ratio"] = float(defect_count / max(valid_count, 1))
    features["valid_density"] = float(valid_count / valid_area)
    features["bbox_aspect_ratio"] = float(valid_width / max(valid_height, 1))
    features["defect_bbox_height_ratio"] = float(defect_height / max(valid_height, 1))
    features["defect_bbox_width_ratio"] = float(defect_width / max(valid_width, 1))
    features["defect_bbox_area_ratio"] = float(defect_bbox_area / valid_area)
    features["centroid_row_norm"] = float((defect_center[0] - valid_center[0]) / (valid_height + 1e-6))
    features["centroid_col_norm"] = float((defect_center[1] - valid_center[1]) / (valid_width + 1e-6))
    features["radial_mean"] = radial_mean
    features["radial_std"] = radial_std
    features["radial_min"] = radial_min
    features["radial_max"] = radial_max
    features["edge_distance_mean"] = edge_mean
    features["edge_distance_std"] = edge_std
    features["edge_distance_min"] = edge_min
    features["edge_distance_max"] = edge_max
    features["row_peak_ratio"] = row_peak
    features["col_peak_ratio"] = col_peak
    features["active_rows_ratio"] = active_rows_ratio
    features["active_cols_ratio"] = active_cols_ratio
    features["component_count"] = float(component_count)
    features["largest_component_ratio"] = largest_ratio
    features["second_component_ratio"] = second_ratio
    features["component_mean_ratio"] = component_mean_ratio
    features["component_std_ratio"] = component_std_ratio
    features["global_anisotropy"] = global_anisotropy
    features["global_orientation"] = global_orientation
    features["largest_component_anisotropy"] = largest_component_anisotropy
    features["largest_component_orientation"] = largest_component_orientation
    features["largest_component_fill_ratio"] = largest_component_fill_ratio
    features["skeleton_ratio"] = skeleton_ratio
    features["skeleton_fill_ratio"] = skeleton_fill_ratio
    features["skeleton_endpoints_ratio"] = skeleton_endpoints_ratio
    features["skeleton_branchpoints_ratio"] = skeleton_branchpoints_ratio
    features["skeleton_orientation_entropy"] = skeleton_orientation_entropy
    features["skeleton_span_area_ratio"] = skeleton_span_area_ratio

    ring_fraction = ring_hist.astype(np.float32) / max(defect_count, 1)
    sector_fraction = sector_hist.astype(np.float32) / max(defect_count, 1)
    quadrant_fraction = quadrant_hist.astype(np.float32).reshape(-1) / max(defect_count, 1)

    for index, value in enumerate(ring_fraction):
        features[f"ring_bin_{index}"] = float(value)
    for index, value in enumerate(sector_fraction):
        features[f"sector_bin_{index}"] = float(value)
    for index, value in enumerate(quadrant_fraction):
        features[f"quadrant_bin_{index}"] = float(value)
    return features
